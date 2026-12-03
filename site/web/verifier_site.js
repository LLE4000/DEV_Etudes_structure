// Parcours du VRAI site, dans Chromium, comme le ferait le bureau : accueil vide, « Nouvelle note », calcul du
// garde-corps (saisie, type, calcul détaillé, choix d'un profilé, deuxième élément, rechargement), puis la poutre.
// Chaque pas est MESURÉ à l'écran : la bonne page, le résultat qui change, aucune erreur JavaScript, aucun débordement,
// aucun nom coupé (mesure exacte du texte), le dessin visible et à sa taille.
//
//   python3 site/web/outils/serveur_local.py 8770 &      (le site avec les en-têtes de _headers, comme Cloudflare)
//   node site/web/verifier_site.js http://127.0.0.1:8770 <dossier_des_captures> [garde|poutre|piege|modules|module:<clé>|formats|formats:<clé>|telecharger|exporter|meteo|sonde|enregistrement|ouverture|pilote|envoi|plaques|nappes|corniere|barres|assemblages|saf|sol|doigt|bibliotheque|bibliotheque_acier|bibliotheque_autres|bureau|note_pdf|note_pdf:<clé>|prix_grues|demarrage[:sous-filtre,…]]
//
// « demarrage[:sous-filtre,…] » délègue à verifier_demarrage.js (le lot S4 : un moteur, pas de rechargement, aperçu,
// fermeture…). SANS filtre — le passage complet —, verifier_demarrage.js est joué AUSSI, à la fin, avec tous ses
// sous-filtres, et son verdict compte dans le code de sortie (revue S4, preuves-demarrage-hors-complet : la promesse
// centrale du lot n'était gardée que si l'on pensait à demander « demarrage »).
// Code de sortie : 0 tout est OK ; 1 un KO (ou un passage qui a planté) ; 3 NON CONCLUANT — aucun défaut vu, mais un
// contrôle a refusé de conclure (le sous-filtre « temps » de demarrage, sur une machine trop chargée : « non mesurable »).
// Un passage non mesuré n'est jamais un succès silencieux : le bilan le nomme, et le code n'est pas 0.
const { chromium, devices } = require('playwright');
const path = require('path');
const BASE = process.argv[2] || 'http://127.0.0.1:8770';
const OUT = process.argv[3] || '.';
const FILTRE = process.argv[4] || '';

// ---------------------------------------------------------------- le filtre « demarrage » (verifier_demarrage.js)
const DEMARRAGE = path.join(__dirname, 'verifier_demarrage.js');
// les sous-filtres de demarrage que joue un filtre : '' (tous), « a,b » (ceux-là) ; null : ce filtre ne le joue pas.
// Le passage complet (filtre vide) les joue TOUS (fonction PURE, prouvée par tests/test_site_web.py).
function sousFiltresDemarrage(filtre) {
  const f = String(filtre || '');
  if (!f) return '';
  const m = /^demarrage(?::(.*))?$/.exec(f);
  return m ? (m[1] || '') : null;
}
// un contrôle qui a REFUSÉ de conclure (il le dit dans son nom : « non mesurable »), pas un défaut constaté
const NON_MESURE = /:\s*non mesurable\b/;
// le verdict de verifier_demarrage.js, lu dans son code de sortie ET ses lignes : { code, ko, nonMesures } — code 0 (tout
// OK), 1 (un KO, ou le passage a planté : code 2 ou autre), 3 (ses seuls KO sont des contrôles non mesurés) (PURE)
function bilanDemarrage(statut, texte) {
  const lignes = String(texte || '').split('\n').filter((l) => /^KO {2}/.test(l)).map((l) => l.slice(4));
  const nonMesures = lignes.filter((l) => NON_MESURE.test(l)), ko = lignes.filter((l) => !NON_MESURE.test(l));
  if (statut === 0 && !lignes.length) return { code: 0, ko, nonMesures };
  if (statut === 1 && !ko.length && nonMesures.length) return { code: 3, ko, nonMesures };
  return { code: 1, ko, nonMesures };
}
// le code de sortie du passage : un KO du parcours ou de demarrage → 1 ; sinon un contrôle non mesuré → 3 ; sinon 0 (PURE)
function codeSortie(koParcours, demarrage = { code: 0 }) {
  if (koParcours || demarrage.code === 1) return 1;
  return demarrage.code === 3 ? 3 : 0;
}
// une ligne de bilan, lisible : ce que demarrage a dit
function direBilanDemarrage(d) {
  if (!d.code) return 'demarrage : tout OK';
  const nm = d.nonMesures.length ? ` · ${d.nonMesures.length} NON MESURÉ(S) — ${d.nonMesures.map((l) => `« ${l.split('  ')[0]} »`).join(', ')} : ce passage n'a PAS mesuré, il ne vaut pas succès` : '';
  return `demarrage : ${d.ko.length} KO${d.code === 1 && !d.ko.length && !d.nonMesures.length ? ' (le passage a planté)' : ''}${nm}`;
}
// jouer verifier_demarrage.js (un processus à part) : ses lignes passent telles quelles à l'écran ET sont lues pour le bilan
function jouerDemarrage(sous) {
  return new Promise((ok) => {
    const enfant = require('child_process').spawn(process.execPath, [DEMARRAGE, BASE, OUT, sous], { stdio: ['ignore', 'pipe', 'inherit'] });
    let texte = '';
    enfant.stdout.setEncoding('utf8');   // (un caractère accentué coupé entre deux morceaux reste entier)
    enfant.stdout.on('data', (x) => { process.stdout.write(x); texte += x; });
    enfant.on('error', (e) => { console.error(e); ok(bilanDemarrage(2, texte)); });
    enfant.on('close', (statut) => ok(bilanDemarrage(statut ?? 2, texte)));
  });
}
const SOUS_DEMARRAGE = sousFiltresDemarrage(FILTRE);
// « demarrage[:sous-filtre] » seul : verifier_demarrage.js, et rien d'autre
const DELEGUE = require.main === module && !!FILTRE && SOUS_DEMARRAGE !== null;
if (DELEGUE) {
  jouerDemarrage(SOUS_DEMARRAGE).then((d) => {
    console.log(`bilan : ${direBilanDemarrage(d)}`);
    process.exit(codeSortie(0, d));
  });
}

// ================================================================ les aides partagées par tous les filtres (lot S4)
// Elles sont définies HORS du parcours et exportées (module.exports, en bas) : un essai les charge sans lancer le
// parcours (require.main n'est pas ce fichier), pour les prouver sur des pages factices — mutations comprises.

// ---------------------------------------------------------------- le signal « écran prêt »
// (docs/site/REFONTE_ETABLI.md, S4-D7 et C1-C14) app.js pose body[data-montage] (le jeton du montage, avant d'ouvrir
// l'écran) ; l'écran pose body[data-ecran] ∈ demarrage | apercu | pret | erreur ; en erreur, le bandeau
// .et-demarre[data-etat="erreur"]. Les 36 lectures de l'ancien voile passent par ces deux aides, et par elles seules.
// Sans body[data-ecran], c'est une erreur TOUT DE SUITE (« signal de démarrage absent ») : l'attente de 180 s, puis
// l'exception hors de tout bilan, c'était le défaut à éviter.
// (Étape 4 de l'ordre de travail, faite à l'intégration du lot S4, le 10/11/2026 : le repli sur l'ancien voile #demarrage
// est retiré — un voile revenu sans body[data-ecran] est un signal ABSENT, plus un écran prêt. « #demarrage absent »
// est un contrôle : test_site_web « aucun id=demarrage », et le filtre demarrage · statique sur les 21 pages servies.)
const SIGNAL_ABSENT = 'signal de démarrage absent';
// le jeton du montage courant (body[data-montage]) : null sur l'ancien site, ou hors d'un écran monté par app.js
const montage = (pg) => pg.evaluate(() => {
  const v = document.body ? document.body.dataset.montage : undefined;
  return v === undefined || v === '' ? null : Number(v);
});
// attend l'écran PRÊT (ou en erreur) ; rend « pret » ou « erreur ».
//   apres : le jeton de montage lu AVANT une navigation dans le même document — l'écran attendu est un montage
//           POSTÉRIEUR (data-montage > apres), jamais l'écran d'avant ni la valeur statique copiée de la page cible ;
//   exigerPret : un écran en erreur lève (l'appelant attendait le voile caché, rien d'autre) ;
//   delai : le plafond de l'attente (180 s par défaut, comme avant).
async function pretEcran(pg, { apres = null, exigerPret = false, delai = 180000 } = {}) {
  const lire = async () => (await pg.waitForFunction((apres) => {
    const b = document.body;
    if (b && b.hasAttribute('data-ecran')) {
      if (apres !== null && apres !== undefined) {
        if (!b.hasAttribute('data-montage')) return 'sans-montage';
        if (!(Number(b.dataset.montage) > apres)) return false;
      }
      const e = b.dataset.ecran;
      return e === 'pret' || e === 'erreur' ? e : false;
    }
    // (le document se lit encore : le signal peut ne pas être né)
    return document.readyState === 'loading' ? false : 'absent';
  }, apres, { timeout: delai })).jsonValue();
  let r = await lire();
  // (un seul second regard, 300 ms plus tard : l'instant d'un échange de body, entre la copie des attributs de la page
  //  cible et le montage de son écran, ne doit pas passer pour un signal absent)
  if (r === 'absent') { await pg.waitForTimeout(300); r = await lire(); }
  if (r === 'absent') throw new Error(SIGNAL_ABSENT);
  if (r === 'sans-montage') throw new Error('jeton de montage absent : body[data-ecran] sans body[data-montage]');
  if (exigerPret && r === 'erreur') throw new Error(`l'écran est en erreur : ${await echecEcran(pg)}`);
  return r;
}
// l'échec du démarrage, LU : '' si l'écran n'a pas échoué, sinon le texte de l'échec (jamais vide). Il EXIGE qu'un signal
// existe : sans body[data-ecran], il lève (« absent » ne vaut pas « pas d'échec » — sans cette règle, un
// contrôle « pas d'erreur » passe toujours, quoi qu'il arrive).
async function echecEcran(pg) {
  const r = await pg.evaluate(() => {
    const b = document.body;
    const net = (t) => String(t || '').replace(/\s+/g, ' ').trim();
    if (b && b.hasAttribute('data-ecran')) {
      const bandeau = document.querySelector('.et-demarre[data-etat="erreur"]');
      if (b.dataset.ecran !== 'erreur' && !bandeau) return { echec: '' };
      return { echec: (bandeau && net(bandeau.textContent))
        || `écran en erreur (data-ecran=${b.dataset.ecran}${bandeau ? '' : ', sans bandeau .et-demarre[data-etat=erreur]'})` };
    }
    return { absent: true };
  });
  if (r.absent) throw new Error(SIGNAL_ABSENT);
  return r.echec;
}

// le bandeau d'ERREUR du démarrage, tel que l'œil le voit (revue S4, preuves-bandeau-erreur : « la page le dit » ne se
// lit pas dans body[data-ecran], qui passait sans aucun bandeau) : le bandeau .et-demarre[data-etat=erreur] VU
// (checkVisibility, au moins 40 × 10 px, dans l'écran), son texte, et son bouton « Recharger » VU, dans l'écran, sous le
// doigt (elementFromPoint)
async function bandeauErreur(pg) {
  return pg.evaluate(() => {
    const vu = (e) => !!e && e.checkVisibility({ visibilityProperty: true, opacityProperty: true });
    const W = innerWidth, H = innerHeight;
    const dans = (r) => r.left >= -0.5 && r.top >= -0.5 && r.right <= W + 0.5 && r.bottom <= H + 0.5;
    const b = [...document.querySelectorAll('.et-demarre[data-etat="erreur"]')].find(vu);
    if (!b) return { vu: false, texte: '', recharger: false, ecran: document.body ? document.body.dataset.ecran : null };
    const r = b.getBoundingClientRect(), x = b.querySelector('[data-recharger]');
    const rx = x && vu(x) ? x.getBoundingClientRect() : null;
    const h = rx ? document.elementFromPoint(rx.left + rx.width / 2, rx.top + rx.height / 2) : null;
    return { vu: r.width >= 40 && r.height >= 10 && dans(r), taille: [Math.round(r.width), Math.round(r.height)], texte: b.textContent.replace(/\s+/g, ' ').trim(),
      recharger: !!rx && dans(rx) && !!h && x.contains(h), ecran: document.body.dataset.ecran };
  });
}
// le bandeau d'erreur dit-il « la page le dit » : VU, « n'a pas pu démarrer », « Recharger » VU
const bandeauDit = (be) => be.vu && be.recharger && /n'a pas pu démarrer/.test(be.texte);

// ---------------------------------------------------------------- le travailleur, vu de la page (le proxy des réponses)
// Une réponse peut être SIMULÉE (window.__simuler), RETOUCHÉE (window.__retoucher) ou RETARDÉE (window.__retarder), pour
// les gestes dont le moteur n'a pas la réponse (télécharger), qu'aucun module ne produit (zéro vue), ou pour une réponse
// TARDIVE (un écran fermé avant qu'elle arrive). ROBUSTE : il enveloppe le setter onmessage ET
// addEventListener('message') (un moteur partagé peut écouter par l'un ou par l'autre — l'ancien proxy, sur le seul
// setter, se taisait en silence, et les contrôles jugeaient alors le vrai moteur). window.__interceptees compte les
// réponses du VRAI travailleur passées par lui (une par message, quel que soit le nombre d'écouteurs) : un contrôle qui
// s'appuie sur le proxy exige d'abord __interceptees > 0, sinon KO « proxy inactif ». Posé par addInitScript, il survit
// aux échanges de page.
//   __retarder(predicat, ms) : chaque message du travailleur (sa donnée, avant retouche) pour lequel predicat est vrai est
//   livré ms plus tard ; rend une fonction qui retire la règle ; __retarder() sans argument les retire toutes.
const proxyTravailleur = () => {
  const W = window.Worker;
  window.__interceptees = 0;
  const regles = [];
  window.__retarder = (predicat, ms) => {
    if (!predicat) { regles.length = 0; return () => {}; }
    const r = { predicat, ms: Number(ms) || 0 };
    regles.push(r);
    return () => { const i = regles.indexOf(r); if (i >= 0) regles.splice(i, 1); };
  };
  // un message → sa livraison (la donnée retouchée, le retard) : calculée UNE fois, partagée par tous les écouteurs
  const vus = new WeakMap();
  const preparer = (ev) => {
    let t = ev && typeof ev === 'object' ? vus.get(ev) : null;
    if (t) return t;
    const d = ev && ev.data;
    let sortie = ev, delai = 0;
    if (d && d.type === 'reponse') {
      window.__interceptees++;
      if (window.__retoucher) sortie = { data: { ...d, json: window.__retoucher(d.json) } };
    }
    for (const r of regles) { try { if (r.predicat(d)) delai = Math.max(delai, r.ms); } catch (e) { /* un prédicat qui lève ne retarde pas */ } }
    t = { sortie, delai };
    if (ev && typeof ev === 'object') vus.set(ev, t);
    return t;
  };
  const appeler = (f, cible, ev) => (typeof f === 'function' ? f.call(cible, ev) : f && typeof f.handleEvent === 'function' ? f.handleEvent(ev) : undefined);
  const livrer = (f, cible, ev) => {
    const { sortie, delai } = preparer(ev);
    if (delai > 0) setTimeout(() => appeler(f, cible, sortie), delai);
    else appeler(f, cible, sortie);
  };
  window.Worker = class extends W {
    constructor(...a) {
      super(...a);
      this.__f = null;
      this.__enveloppes = new Map();
    }
    set onmessage(f) {
      this.__f = f || null;
      super.onmessage = f ? (ev) => livrer(f, this, ev) : null;
    }
    get onmessage() { return this.__f; }
    addEventListener(type, f, o) {
      if (type !== 'message' || !f) return super.addEventListener(type, f, o);
      let e = this.__enveloppes.get(f);
      if (!e) { e = (ev) => livrer(f, this, ev); this.__enveloppes.set(f, e); }
      return super.addEventListener(type, e, o);
    }
    removeEventListener(type, f, o) {
      if (type === 'message' && f && this.__enveloppes.has(f)) return super.removeEventListener(type, this.__enveloppes.get(f), o);
      return super.removeEventListener(type, f, o);
    }
    postMessage(m, ...reste) {
      const rep = window.__simuler && m && typeof m.requete === 'string' ? window.__simuler(JSON.parse(m.requete)) : null;
      if (rep) {
        // une réponse simulée va à TOUS les écouteurs (le setter et addEventListener), sans passer par le compte
        const ev = { data: { type: 'reponse', id: m.id, json: JSON.stringify(rep) } };
        setTimeout(() => { if (this.__f) appeler(this.__f, this, ev); for (const f of this.__enveloppes.keys()) appeler(f, this, ev); }, 30);
        return undefined;
      }
      return super.postMessage(m, ...reste);
    }
  };
};
// le compte du proxy, lu dans la page (0 si le proxy n'y est pas)
const interceptees = (pg) => pg.evaluate(() => window.__interceptees || 0);

// (intégration du lot C) LA BASE DES PRIX DES GRUES, semée dans un navigateur neuf : le module « Prix des grues » ne calcule
// rien sans elle (« Aucune base des prix sur cet appareil »), et son import est un geste de l'utilisateur, joué par la partie
// « prix_grues ». Les contrôles COMMUNS (formats, note PDF) supposaient une base déjà là : 14 rouges hérités (identiques sur
// 766659c), le harnais SUIT. La graine est ce que l'import écrit (api_web/prix_grues._importer : carnet = [le JSON du
// fichier], js/carnet.js : stab.carnets.v1), et seulement si ce navigateur n'a pas déjà une base.
const BASE_PRIX_TEST = path.join(__dirname, '..', '..', 'tests', 'donnees', 'prix_grues_base_test.json');
async function semerBasePrix(contexte) {
  const base = JSON.parse(require('fs').readFileSync(BASE_PRIX_TEST, 'utf8'));
  await contexte.addInitScript((base) => {
    try {
      const cle = 'stab.carnets.v1';
      let c = null;
      try { c = JSON.parse(localStorage.getItem(cle) || 'null'); } catch (e) { return; }      // (une mémoire illisible : on n'y touche pas)
      if (!c || typeof c !== 'object' || Array.isArray(c) || typeof c.modules !== 'object' || !c.modules) c = { modules: {} };
      if (Array.isArray(c.modules.prix_grues) && c.modules.prix_grues.length) return;
      c.modules.prix_grues = [base];
      localStorage.setItem(cle, JSON.stringify(c));
    } catch (e) { /* stockage refusé : le contrôle le dira */ }
  }, base);
}

// ---------------------------------------------------------------- PASSAGE=1 : ouvrir un écran DANS l'application
// Sans PASSAGE, ouvrir(pg, url) est page.goto(url) : un document neuf. Avec PASSAGE=1 (variable d'environnement, lue à
// chaque appel), il injecte <a href=url> dans le body courant et le CLIQUE : la vraie porte de navigation (après S4,
// app.js l'intercepte et échange la page dans le même document ; sur l'ancien site, le clic recharge le document, et
// c'est normal). Une page qui n'est pas encore sur le site (about:blank) passe d'abord par l'accueil (une navigation
// ordinaire), puis clique — sauf si la cible EST l'accueil. Rend le jeton de montage lu AVANT le clic (null pour un
// document neuf, et sur l'ancien site) : à passer à pretEcran({ apres }).
async function ouvrir(pg, url, { accueil = `${BASE}/` } = {}) {
  if (process.env.PASSAGE !== '1') { await pg.goto(url); return null; }
  const cible = new URL(url, accueil);
  let ici = null;
  try { ici = new URL(pg.url()); } catch (e) { /* pas d'adresse lisible */ }
  if (!ici || ici.origin !== cible.origin) {
    if (new URL(accueil).pathname === cible.pathname || /^\/(index\.html)?$/.test(cible.pathname)) { await pg.goto(cible.href); return null; }
    await pg.goto(accueil);
    ici = new URL(pg.url());
  }
  // (une ancre seule ne navigue pas : un goto, comme sans PASSAGE)
  if (ici.origin === cible.origin && ici.pathname === cible.pathname && ici.search === cible.search && cible.hash) { await pg.goto(cible.href); return null; }
  const m0 = await montage(pg);
  const s0 = await pg.evaluate(() => (window.__passage = Math.random()));
  await pg.evaluate((href) => {
    const a = document.createElement('a');
    a.href = href; a.id = 'passage-harnais'; a.textContent = 'passage';
    a.style.cssText = 'position:fixed;left:0;top:0;z-index:2147483647;display:block;width:32px;height:32px;background:#f0f;color:#000;font:10px sans-serif';
    document.body.appendChild(a);
  }, cible.href);
  await Promise.all([pg.waitForNavigation({ timeout: 60000 }),
    pg.click('#passage-harnais', { timeout: 10000 }).catch(() => pg.$eval('#passage-harnais', (a) => a.click()))]);
  // (intégration du lot S4 : un clic qui RECHARGE le document n'est pas un passage dans l'application ; sans ce garde,
  //  le jeton de montage du document neuf ne dépassait jamais celui d'avant et pretEcran attendait 180 s pour rien)
  if ((await pg.evaluate(() => window.__passage).catch(() => undefined)) !== s0) throw new Error(`PASSAGE : le clic vers ${cible.pathname} a rechargé le document (navigation ordinaire, pas un passage dans l'application)`);
  return m0;
}

const principal = async () => {
  // une locale UTF-8 pour Chromium : sous la locale « C » d'un serveur, il ne sait pas écrire un nom de fichier accentué
  // sur le disque et enregistre « download » (mesuré : « Contrôle - « essai ».json » → « download ») — les postes du bureau
  // sont en UTF-8
  const b = await chromium.launch({ env: { ...process.env, LANG: process.env.LANG || 'C.UTF-8' } });
  let ko = 0;
  const verif = (nom, cond, info = '') => { console.log(`${cond ? 'OK' : 'KO'}  ${nom}${info ? '  ' + info : ''}`); if (!cond) ko++; };
  const ctx = await b.newContext({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 2 });
  const p = await ctx.newPage();
  const erreurs = [];
  p.on('pageerror', (e) => erreurs.push(e.message));
  p.on('console', (m) => { if (m.type() === 'error') erreurs.push(m.text().slice(0, 300)); });
  const capture = (nom) => p.screenshot({ path: path.join(OUT, `site_${nom}.png`) });
  // ce que l'œil voit : débordement, noms coupés (mesure au texte près), dessin à sa taille
  const mesure = () => p.evaluate(() => {
    const vis = (e) => e && e.checkVisibility({ visibilityProperty: true, opacityProperty: true });
    const large = (e) => { const r = document.createRange(); r.selectNodeContents(e); return r.getBoundingClientRect().width; };
    const coupes = [...document.querySelectorAll('.prof > span:not(.leger), .el .l1 b, .row > label > span:not(.sym), .ni .t, .pk-row .nm, .tile .nm, .rows .seg.full button')]
      .filter(vis).filter((e) => e.scrollWidth > e.clientWidth + 1 || large(e) > e.getBoundingClientRect().width + 0.01).map((e) => e.textContent.trim());
    const svg = [...document.querySelectorAll('.view.on svg')].find(vis);
    const r = svg ? svg.getBoundingClientRect() : null;
    // une valeur saisie s'écrit à l'encre : la couleur CALCULÉE du champ, comparée à celle de --ink
    const sonde = document.createElement('span'); sonde.style.color = 'var(--ink)'; document.body.appendChild(sonde);
    const encre = getComputedStyle(sonde).color; sonde.remove();
    const gris = [...document.querySelectorAll('.field:not(.locked) input, .field:not(.locked) select')].filter(vis)
      .filter((e) => getComputedStyle(e).color !== encre).map((e) => e.dataset.chemin || e.id);
    // le contenu de la vue ouverte (un dessin, ou un tableau) : sa taille lue à l'écran
    const bloc = [...document.querySelectorAll('.view.on .draw > *')].find(vis);
    const rb = bloc ? bloc.getBoundingClientRect() : null;
    // un champ de TEXTE (un nom) s'écrit sans chiffres tabulaires : le trait d'union, rendu dans la police CALCULÉE du
    // champ, a sa largeur ordinaire (en tabulaire, « Garde-corps 1 » se lisait « Garde - corps 1 »)
    const trait = (cs, fvn) => { const t = document.createElement('span'); t.style.cssText = `position:absolute;white-space:pre;font:${cs.font};font-variant-numeric:${fvn}`;
      t.textContent = '-'; document.body.appendChild(t); const l = t.getBoundingClientRect().width; t.remove(); return l; };
    // (et le nom de l'élément ouvert, un champ de la ligne de l'élément en tête du panneau de gauche : la poutre, la dalle)
    const tabulaires = [...document.querySelectorAll('#donnees .field.text input, #donnees .field.area textarea, .panel.left .phead input.et-elt-nom')].filter(vis)
      .filter((e) => { const cs = getComputedStyle(e); return trait(cs, cs.fontVariantNumeric) > trait(cs, 'normal') + 0.2; }).map((e) => e.dataset.chemin);
    return { deborde: document.documentElement.scrollWidth > innerWidth, coupes, gris, tabulaires, svg: r ? [Math.round(r.width), Math.round(r.height)] : null,
      vue: rb ? [Math.round(rb.width), Math.round(rb.height)] : null };
  });
  // (refonte du 11/11/2026 : les modules passés ce jour-là sur l'établi compact) ce que l'œil LIT : dans CHAQUE rubrique
  // des données, une valeur saisie se lit en entier dans son champ (« 1 100 » ne se lit pas « 1 10 », vu sur la première
  // capture du garde-corps) ; à droite, ce qu'une vérification compare se lit en entier. Les rubriques sont ouvertes
  // l'une après l'autre (l'accordéon n'en montre qu'une), puis la première est rouverte.
  const REFONTE_1111 = ['garde_corps', 'flambement', 'profil', 'sol', 'soudures', 'plancher', 'assemblages'];
  const lisibles = async (pg) => {
    const out = { rubriques: 0, champs: [], cmps: [] };
    const lire = () => pg.evaluate(() => {
      const vis = (e) => e && e.checkVisibility({ visibilityProperty: true, opacityProperty: true });
      // les champs NUMÉRIQUES (une valeur, qui doit se lire entière) : un champ de texte libre — une source, un nom de
      // fiche — peut être plus long que sa case, il défile (trouvé sur le plancher, 12/11/2026 : « Source » du hourdis).
      // Un champ numérique qu'on peut VIDER (data-vide, « vide = défaut » : la hauteur H du garde-corps, « 1 100 ») porte
      // data-sorte « texte » mais reste une valeur : il est lu (intégration du lot B, point 24)
      return [...document.querySelectorAll('#donnees .field input:not([type=checkbox]):not([data-sorte="texte"]:not([data-vide]))')].filter(vis)
        .filter((e) => e.scrollWidth > e.clientWidth + 1).map((e) => `${e.dataset.chemin} « ${e.value} »`);
    });
    const n = await pg.$$eval('#donnees .sec', (e) => e.length);
    for (let i = 0; i < n; i++) {
      const ouverte = await pg.$$eval('#donnees .sec', (e, k) => e[k].classList.contains('open'), i);
      if (!ouverte) { await (await pg.$$('#donnees .sec > .sechd'))[i].click(); await pg.waitForTimeout(160); }
      if (await pg.$$eval('#donnees .sec', (e, k) => e[k].classList.contains('open'), i)) { out.rubriques += 1; out.champs.push(...await lire()); }
      out.champs = [...new Set(out.champs)];
    }
    if (n && !(await pg.$$eval('#donnees .sec', (e) => e[0].classList.contains('open')))) {
      await (await pg.$$('#donnees .sec > .sechd'))[0].click(); await pg.waitForTimeout(160);
    }
    out.cmps = await pg.evaluate(() => [...document.querySelectorAll('#resultat .el.vc .l2 .cmp')]
      .filter((e) => e.checkVisibility({ visibilityProperty: true, opacityProperty: true }) && e.scrollWidth > e.clientWidth + 1)
      .map((e) => e.textContent.trim().slice(0, 50)));
    return out;
  };
  // (colonne de gauche compacte : la poutre, la dalle — construire.ARBRE_COMPACT) la LIGNE de l'élément ouvert, que
  // js/etabli.js pose dans l'en-tête du panneau des données, à côté d'« Annuler » et « Rétablir ». Ce que l'œil voit :
  // chaque pièce (le nom, la liste, copier, supprimer, puis Annuler, Rétablir, replier) visible et à une taille LUE, dans
  // l'en-tête, sur une seule rangée, sans chevauchement, dans cet ordre ; ``doigt`` : chaque cible à tant de px au moins.
  // ``nomEntier`` : le nom se lit en entier dans son champ (à l'appelant d'en juger : un nom long cède, c'est voulu).
  // null : la page n'a pas cette ligne (un établi ordinaire).
  const ligneElement = (pg, doigt = 0) => pg.evaluate((doigt) => {
    const ph = document.querySelector('.panel.left .phead'), l = ph && ph.querySelector(':scope > .et-elt > .et-elsel');
    if (!l) return null;
    const vu = (e) => !!e && e.checkVisibility({ visibilityProperty: true, opacityProperty: true });
    if (!vu(l)) return { fautes: ['la ligne ne se voit pas'] };
    const nommer = (e) => (e.classList.contains('et-elt-nom') ? 'nom' : e.classList.contains('et-elt-liste') ? 'liste' : e.classList.contains('et-verrou') ? 'verrou'
      : e.hasAttribute('data-dupliquer-index') ? 'copier' : e.hasAttribute('data-supprimer') ? 'supprimer' : e.dataset.historique || (e.dataset.coll ? 'replier' : e.id || e.className));
    // (la dalle, 13/11/2026 : le CADENAS dans la ligne, avant copier ; « Annuler », « Rétablir » et « Replier » en haut à
    //  gauche du DESSIN au PC et à la tablette — construire.OUTILS_AU_DESSIN —, dans l'en-tête des données au téléphone)
    const auDessin = document.body.dataset.outilsDessin === '1' && !vu(ph.querySelector('[data-historique="annuler"]'));
    const ATTENDUES = ['nom', 'liste', ...(l.querySelector('.et-verrou') ? ['verrou'] : []), 'copier', 'supprimer', ...(auDessin ? [] : ['annuler', 'retablir'])];
    // (la liste : son BOUTON — le menu, caché, n'a pas de place ; « Calcul… » n'en a que pendant un calcul : ignoré)
    const pieces = [...l.children, ...ph.children].filter((e) => !e.classList.contains('et-elt') && vu(e)).map((e) => {
      const r = (e.classList.contains('et-elt-liste') ? e.querySelector('[data-menu]') : e).getBoundingClientRect();
      return { n: nommer(e), r, t: `${Math.round(r.width)}×${Math.round(r.height)}` };
    }).filter((x) => ATTENDUES.includes(x.n) || x.n === 'replier').sort((a, b) => a.r.left - b.r.left);
    const rp = ph.getBoundingClientRect(), cy = (rp.top + rp.bottom) / 2;
    const fautes = ATTENDUES.filter((n) => !pieces.some((x) => x.n === n)).map((n) => `${n} absent ou invisible`);
    const ordre = pieces.map((x) => x.n);
    if (ordre.join() !== [...ATTENDUES, 'replier'].filter((n) => ordre.includes(n)).join()) fautes.push(`dans le désordre : ${ordre.join()}`);
    pieces.forEach((x, i) => {
      const r = x.r;
      if (r.width < 1 || r.height < 1) fautes.push(`${x.n} sans taille (${x.t})`);
      if (r.left < rp.left - 0.5 || r.right > rp.right + 0.5 || r.top < rp.top - 0.5 || r.bottom > rp.bottom + 0.5) fautes.push(`${x.n} sort de l'en-tête`);
      if (Math.abs((r.top + r.bottom) / 2 - cy) > 2) fautes.push(`${x.n} hors de la rangée`);
      if (i && r.left < pieces[i - 1].r.right - 0.5) fautes.push(`${pieces[i - 1].n} / ${x.n} se chevauchent`);
      if (doigt && Math.min(r.width, r.height) < doigt - 0.5) fautes.push(`${x.n} ${x.t} (moins de ${doigt} px au doigt)`);
    });
    if (ph.scrollWidth > ph.clientWidth + 1 || l.scrollWidth > l.clientWidth + 1) fautes.push('la ligne déborde de l\'en-tête');
    let outils = '';
    if (auDessin) {
      // les outils du dessin : replier, annuler, rétablir — visibles, dans cet ordre, sur une rangée, à gauche des vues
      // (sans les toucher), chacun à la taille du doigt quand il le faut
      const bo = [...document.querySelectorAll('.ctool > .et-outils > button')].filter(vu);
      const noms = bo.map((e) => e.dataset.historique || (e.dataset.coll ? 'replier' : '?'));
      outils = noms.join();
      if (outils !== 'replier,annuler,retablir') fautes.push(`outils du dessin : ${outils || 'absents'}`);
      const rv = document.querySelector('#vues') && document.querySelector('#vues').getBoundingClientRect();
      const rc = document.querySelector('.canvas').getBoundingClientRect();
      bo.forEach((e, i) => {
        const r = e.getBoundingClientRect();
        if (r.left < rc.left - 0.5 || r.top < rc.top - 0.5) fautes.push(`${noms[i]} hors du dessin`);
        if (rv && r.right > rv.left + 0.5 && r.left < rv.right) fautes.push(`${noms[i]} sur les vues`);
        if (i && r.left < bo[i - 1].getBoundingClientRect().right - 0.5) fautes.push(`${noms[i - 1]} / ${noms[i]} se chevauchent`);
        if (doigt && Math.min(r.width, r.height) < doigt - 0.5) fautes.push(`${noms[i]} ${Math.round(r.width)}×${Math.round(r.height)} (moins de ${doigt} px au doigt)`);
      });
    }
    if (document.documentElement.scrollWidth > innerWidth) fautes.push('la page déborde');
    const n = l.querySelector('input.et-elt-nom') || l.querySelector('.et-elt-nom.lu > span');
    return { fautes, nomEntier: !!n && n.scrollWidth <= n.clientWidth + 1, pieces: pieces.map((x) => `${x.n} ${x.t}`).join(', '),
      entete: `${Math.round(rp.width)}×${Math.round(rp.height)}`, ...(auDessin ? { outils } : {}) };
  }, doigt);
  // la LISTE des éléments, le menu de cette ligne : l'ouvrir (un clic, ou un appui au doigt), puis ce que l'œil voit —
  // dans l'écran, chaque entrée atteinte (le point touché en son centre est bien elle : rien ne la couvre), les noms
  // (l'ouvert coché, marqué d'une étoile), « Ajouter … », le compte sur le bouton. Le menu reste ouvert : l'appelant le
  // referme (Échap, ou le bouton de nouveau).
  const LISTE_ELT = '.panel.left .phead .et-elt .et-elt-liste';
  const listeElement = async (pg, auDoigt = false) => {
    if (auDoigt) await pg.tap(`${LISTE_ELT} [data-menu]`); else await pg.click(`${LISTE_ELT} [data-menu]`);
    await pg.waitForTimeout(150);
    return pg.evaluate((s) => {
      const m = document.querySelector(s), l = m.querySelector('.et-mn-l'), q = l.getBoundingClientRect(), entrees = [...l.querySelectorAll('button')];
      const atteinte = (e) => { const r = e.getBoundingClientRect(), x = document.elementFromPoint((r.left + r.right) / 2, (r.top + r.bottom) / 2); return !!x && e.contains(x); };
      return { vu: l.checkVisibility({ visibilityProperty: true, opacityProperty: true }), ouvert: m.querySelector('[data-menu]').getAttribute('aria-expanded') === 'true',
        dedans: q.left >= -0.5 && q.top >= -0.5 && q.right <= innerWidth + 0.5 && q.bottom <= innerHeight + 0.5, touche: entrees.length > 1 && entrees.every(atteinte),
        items: [...l.querySelectorAll('[data-activer]')].map((x) => x.querySelector('.nom').textContent + (x.classList.contains('on') && x.getAttribute('aria-checked') === 'true' ? '*' : '')).join(),
        ajouter: ((l.querySelector('[data-ajouter]') || {}).textContent || '').trim(), compte: (m.querySelector('[data-menu] .n') || {}).textContent || '',
        hMin: Math.round(Math.min(...entrees.map((x) => x.getBoundingClientRect().height))), boite: [q.left, q.top, q.right, q.bottom].map(Math.round).join(',') };
    }, LISTE_ELT);
  };
  const verdict = () => p.evaluate(() => document.querySelector('.verdict')?.textContent.replace(/\s+/g, ' ').trim() || '');
  const pret = (o) => pretEcran(p, o);
  const calme = () => p.waitForFunction(() => !document.querySelector('.calcule.on'), null, { timeout: 60000 });

  // ---------------------------------------------------------------- l'accueil, vide
  await p.goto(`${BASE}/index.html`);
  await p.waitForTimeout(300);
  // la politique de sécurité de _headers est active (outils/serveur_local.py l'applique, comme Cloudflare) : un script
  // écrit dans la page ne s'exécute pas. Tout le parcours qui suit tourne donc SOUS cette politique.
  const nCsp = erreurs.length;
  const inline = await p.evaluate(() => { const s = document.createElement('script'); s.textContent = 'window.__inline = 1'; document.head.appendChild(s); return window.__inline; });
  await p.waitForTimeout(150);
  verif('politique de sécurité active : un script écrit dans la page est refusé', inline === undefined,
    inline === undefined ? '' : 'servir avec site/web/outils/serveur_local.py');
  erreurs.splice(nCsp, erreurs.length - nCsp, ...erreurs.slice(nCsp).filter((x) => !/Content Security Policy/.test(x)));
  verif('accueil vide : il le dit', await p.isVisible('.vide'));
  // les tuiles ouvertes sont exactement les modules du registre (js/modules.js) ; les autres disent « bientôt ». Une tuile
  // ouvre la fenêtre « Nouvelle note » (data-nouvelle-module) ou, pour l'établi compact (construire.ETABLI_COMPACT), le
  // calcul lui-même (data-module : un lien direct)
  // (les modules MASQUÉS — docs/site/BIBLIOTHEQUES.md § 2.1 — restent au registre, servis pour les notes existantes, mais
  //  n'ont plus de tuile ; la bibliothèque de la famille a la sienne, à part, et ouvre sa page)
  const registre = await p.evaluate(async () => Object.entries((await import('./js/modules.js')).MODULES).filter(([, m]) => !m.masque).map(([k]) => k).sort().join());
  const masques = await p.evaluate(async () => Object.entries((await import('./js/modules.js')).MODULES).filter(([, m]) => m.masque).map(([k]) => k).sort().join());
  const ouvertes = (await p.$$eval('.tile[data-nouvelle-module], .tile[data-module]',
    (t) => t.map((x) => x.dataset.nouvelleModule || x.dataset.module))).sort().join();
  const total = await p.$$eval('.tile:not(.biblio)', (t) => t.length);
  verif('accueil : les modules visibles du registre sont ouverts, les autres « bientôt », les masqués absents',
    ouvertes === registre && (await p.$$eval('.tile.bientot', (t) => t.length)) === total - registre.split(',').length, `${ouvertes} / ${registre} · masqués : ${masques}`);
  // (révision du 09/11/2026 : la carte est ÉTROITE et HAUTE, à gauche du bloc de sa famille, les modules dans leur grille à
  //  sa droite — la forme ici, la mesure à chaque format dans le filtre « bibliotheque »)
  const biblios = await p.$$eval('.tile.biblio', (t) => t.map((x) => ({ k: x.dataset.bibliotheque, href: x.getAttribute('href'), nom: x.querySelector('.nm').textContent.replace(/\s+/g, ' ').trim(),
    premiere: x === x.parentElement.firstElementChild && x.parentElement.matches('.famille > .tiles.fam-b'),
    droite: !!x.nextElementSibling && x.nextElementSibling.matches('.tiles') && x.nextElementSibling.querySelectorAll('.tile:not(.biblio)').length > 0 && !x.nextElementSibling.nextElementSibling })));
  // (BIB5 : la Bibliothèque Acier a sa carte aussi, à gauche du bloc Acier ; le Catalogue des profilés qu'elle porte est masqué)
  verif('accueil : les Bibliothèques Béton armé et Acier sont des cartes à part, à gauche du bloc de leur famille, leurs modules dans leur grille à leur droite, et visent leur page',
    biblios.length >= 2 && biblios.every((b) => b.premiere && b.droite && b.href === `bibliotheque-${b.k}`) && biblios.some((b) => b.k === 'beton' && b.nom === 'Bibliothèque Béton armé')
    && biblios.some((b) => b.k === 'acier' && b.nom === 'Bibliothèque Acier') && masques.split(',').includes('catalogue'), JSON.stringify(biblios));
  verif('accueil : le volet « Modules » du rail commence par les bibliothèques (Béton armé, Acier) et ne liste pas les masqués',
    await p.evaluate(async (masques) => { const labels = [...document.querySelectorAll('.modpanel .navlabel')].map((x) => x.textContent); const liens = [...document.querySelectorAll('.modpanel .navitem')].map((x) => x.getAttribute('href') || '');
      const MODS = (await import('./js/modules.js')).MODULES;
      return labels[0] === 'Bibliothèques' && liens.some((h) => h === 'bibliotheque-beton') && liens.some((h) => h === 'bibliotheque-acier')
        && masques.split(',').filter(Boolean).every((k) => !liens.includes(MODS[k].page) && !document.querySelector(`.mopt[data-module="${k}"]`)); }, masques));
  let m = await mesure();
  verif('accueil : rien ne déborde, aucun nom coupé', !m.deborde && !m.coupes.length, m.coupes.join(', '));
  await capture('accueil_vide');

  async function nouvelle(module, chantier, dossier, nom) {
    await p.goto(`${BASE}/index.html`);
    await p.click('#ouvrir-nouvelle');
    let m0 = null;
    verif(`« Nouvelle note » (${module}) : la fenêtre s'ouvre`, await p.isVisible('#nouvelle .mcard'));
    await p.fill('#nn-chantier', chantier); await p.fill('#nn-dossier', dossier); await p.fill('#nn-nom', nom);
    if (await p.$(`.mopt[data-module="${module}"]`)) {
      await p.click(`.mopt[data-module="${module}"]`);
      m0 = await montage(p);
      await Promise.all([p.waitForNavigation(), p.click('#nn-creer')]);
    } else {
      // un module MASQUÉ (js/modules.js « masque ») : plus d'entrée dans « Nouvelle note », mais sa page reste servie et
      // crée la note depuis l'adresse (js/etabli.js)
      const page = await p.evaluate(async (k) => (await import('./js/modules.js')).MODULES[k].page, module);
      await p.goto(`${BASE}/${page}?${new URLSearchParams({ nom, chantier, dossier })}`);
    }
    const t0 = Date.now();
    await pret({ apres: m0 });
    const echec = await echecEcran(p);
    verif(`${module} : le moteur démarre dans le navigateur`, !echec, echec || `${Date.now() - t0} ms`);
    verif(`${module} : le nom de la note et le chantier sont repris`, (await p.inputValue('#nom-note')) === nom && (await p.textContent('#fil-chantier')).includes(chantier));
  }

  if (!FILTRE || FILTRE === 'garde') {
    // ---------------------------------------------------------------- le garde-corps
    await nouvelle('garde_corps', 'Réalex', 'Garde-corps', 'Garde-corps terrasse R+1');
    let v0 = await verdict();
    // (audit du 28/11/2026, GC-13 — le harnais suit) les barreaux plats de champ sont vérifiés au DÉVERSEMENT : le cas par défaut
    // est gouverné par les barreaux Plat 30x8 à 78 % (avant : le montant M2, 64 %) — valeur du moteur Python (etat.verifier)
    verif('garde-corps : le résultat du moteur (78 %)', /78\s?%/.test(v0), v0);
    verif('garde-corps : une ligne par élément', (await p.$$eval('#resultat .el', (e) => e.length)) >= 5);
    m = await mesure();
    verif('garde-corps : le dessin est visible et à sa taille', m.svg && m.svg[0] > 400 && m.svg[1] > 300, JSON.stringify(m.svg));
    verif('garde-corps : rien ne déborde, aucun nom coupé', !m.deborde && !m.coupes.length, m.coupes.join(', '));
    verif('garde-corps : chaque valeur saisie s\'écrit à l\'encre', !m.gris.length, m.gris.join(', '));
    verif('garde-corps : un nom s\'écrit sans chiffres tabulaires (« Garde-corps 1 », pas « Garde - corps 1 »)', !m.tabulaires.length, m.tabulaires.join(', '));
    await capture('garde_corps');
    // une saisie
    await p.fill('input[data-chemin="geometrie/H"]', '1300');
    await p.press('input[data-chemin="geometrie/H"]', 'Enter');
    await calme();
    // (GC-13) à H = 1 300 mm, les barreaux de 1 150 mm gouvernent à 98 % (le montant M2 reste à 89 %) — moteur Python
    verif('H = 1 300 mm : le résultat suit (98 %)', /98\s?%/.test(await verdict()), await verdict());
    // le calcul détaillé
    // (l'établi compact, 11/11/2026 : la ligne porte aussi le bouton du profilé — on clique sur ce qu'elle compare)
    await p.click('#resultat .el[data-calcul="montant"] .cmp');
    await p.waitForTimeout(200);
    verif('la ligne du montant ouvre son calcul détaillé', await p.isVisible('.flyout.on.calcul .vtab'));
    await capture('garde_corps_calcul');
    await p.keyboard.press('Escape');
    // le sélecteur, et le plus léger qui tient
    await p.click('#resultat .prof[data-pk="montant"]');
    await p.waitForSelector('.flyout.on.picker .pk-row.cur', { timeout: 60000 });
    m = await mesure();
    verif('le sélecteur s\'ouvre sur le profilé retenu, aucun nom coupé', !m.coupes.length, m.coupes.join(', '));
    await capture('garde_corps_profils');
    const opt = await p.$('.flyout.on .pk-row.opt');
    if (opt) {
      const nomOpt = await opt.getAttribute('data-choix');
      await opt.click();
      await calme();
      verif(`choisir l'optimal (${nomOpt}) le retient`, (await p.textContent('#resultat .prof[data-pk="montant"] span')).trim() === nomOpt);
    }
    // le type change les éléments
    await p.selectOption('select[data-chemin="type"]', 'lisses');
    await calme();
    verif('type « lisses » : la ligne des lisses intermédiaires apparaît', /Lisses \(\d+\)/.test(await p.textContent('#resultat')));
    // l'établi compact dit les noms en COURT (« Montant M2 », « Lisses (2) ») : le nom, le profilé et le taux tiennent sur
    // une ligne du cadre de 316 px, sans être coupés (le profilé se coupait en « RHS 50×25×2,… », l'épaisseur cachée)
    m = await mesure();
    verif('type « lisses » : aucun nom coupé dans le résultat (le profilé des lisses se lit en entier)', !m.coupes.length && !m.deborde, m.coupes.join(', '));
    // un deuxième garde-corps (l'établi compact : la liste de la LIGNE de l'élément, dans l'en-tête du panneau des données)
    const nGardeCorps = () => p.$eval('.panel.left .phead .et-elt .et-elsel[data-elements]', (l) => Number(l.dataset.elements));
    await p.click(`${LISTE_ELT} [data-menu]`);
    await p.click(`${LISTE_ELT} .et-mn-l [data-ajouter]`);
    await calme();
    verif('« Ajouter un garde-corps » : deux éléments dans la note', (await nGardeCorps()) === 2);
    // l'enregistrement : la page rechargée retrouve la note
    await p.reload();
    await pret();
    verif('rechargée, la note garde ses deux garde-corps', (await nGardeCorps()) === 2);
    await p.click(`${LISTE_ELT} [data-menu]`);
    await p.click(`${LISTE_ELT} .et-mn-l [data-activer="0"]`);
    await calme();
    verif('… et le premier garde sa hauteur de 1 300 mm', (await p.inputValue('input[data-chemin="geometrie/H"]')).replace(/\s/g, '') === '1300');
    // sombre
    await p.click('.nav [data-theme-toggle]');
    await p.waitForTimeout(200);
    await capture('garde_corps_sombre');
    await p.click('.nav [data-theme-toggle]');
    // (lot B, brief v12 § 19.1 point 8 — B5 786e21d, 1e9ee76, b3b9fcf) la HAUTEUR H, champ « vide = défaut », aux trois
    // formats (R1) : un clic la VIDE (« 1 100 » en gris), comme tout nombre ; quittée sans rien taper, elle reprend sa valeur
    // et rien ne part ; EFFACÉE exprès (Retour arrière), elle reste vide, « 1 100 par défaut » en gris — le moteur prend
    // 1 100 mm et le DIT : la ligne du résultat, l'en-tête de la rubrique (« H 1100 (défaut) ») ; 0 mm est refusé
    // (« hauteur nulle »). Ce que l'œil voit : le champ et son texte indicatif, la ligne du résultat VISIBLE (au téléphone,
    // dans l'onglet Résultat), l'en-tête lu rubrique REPLIÉE (ouverte, son résumé est caché : site.css).
    // (H est un champ « texte » depuis le lot B ; le contrôle commun des valeurs lisibles le lit par son data-vide — point
    //  24 —, et il est lu AUSSI ici, entier dans sa case, à chaque geste.)
    const PAGE_GC = await p.evaluate(async () => (await import('./js/modules.js')).MODULES.garde_corps.page);
    for (const [fmt, w, h, tel] of [['pc', 1440, 900, false], ['tablette', 1024, 768, false], ['iphone13', 390, 844, true]]) {
      const nom = `garde-corps · champ H · ${fmt}`;
      const cx = await b.newContext({ viewport: { width: w, height: h }, deviceScaleFactor: 2, isMobile: tel, hasTouch: tel });
      const pg = await cx.newPage();
      pg.erreurs = [];
      pg.on('pageerror', (e) => pg.erreurs.push(e.message));
      pg.on('console', (m) => { if (m.type() === 'error') pg.erreurs.push(m.text().slice(0, 300)); });
      const H = '#donnees input[data-chemin="geometrie/H"]';
      const VIS_H = { visibilityProperty: true, opacityProperty: true };
      const nu = (t) => String(t || '').replace(/\s+/g, ' ').trim();
      const calmeH = async () => { await pg.waitForTimeout(150); await pg.waitForFunction(() => !document.querySelector('.calcule.on'), null, { timeout: 60000 }); await pg.waitForTimeout(150); };
      const onglet = async (o) => { if (tel) { await pg.click(`.mtabs [data-onglet="${o}"]`); await pg.waitForTimeout(200); } };
      const toucher = async (s) => { if (tel) await pg.tap(s); else await pg.click(s); await pg.waitForTimeout(150); };
      // le champ H tel que l'œil le voit — sa valeur, son texte indicatif, entier dans sa case — et le refus de la page s'il y en a un
      const lireH = () => pg.evaluate(([s, VIS]) => { const e = document.querySelector(s); const t = document.getElementById('toast');
        return { v: e ? e.value : null, ph: e ? e.placeholder : null, actif: !!e && document.activeElement === e, vu: !!e && e.checkVisibility(VIS), entier: !!e && e.scrollWidth <= e.clientWidth + 1,
          refus: !!t && !t.hidden && t.classList.contains('erreur') && t.checkVisibility() ? t.textContent : '' }; }, [H, VIS_H]);
      // le résultat VU (au téléphone, l'onglet Résultat) : le verdict, les messages visibles
      const resultatH = async () => {
        await onglet('resultat');
        const r = await pg.evaluate((VIS) => { const v = document.querySelector('#resultat .verdict');
          return { verdict: v && v.checkVisibility(VIS) ? v.textContent.replace(/\s+/g, ' ').trim() : '',
            msgs: [...document.querySelectorAll('#resultat .msg')].filter((x) => x.checkVisibility(VIS)).map((x) => x.textContent.replace(/\s+/g, ' ').trim()) }; }, VIS_H);
        await onglet('donnees');
        return r;
      };
      // l'en-tête de la rubrique 1, LU rubrique repliée (on ouvre la 2 — l'accordéon referme la 1 —, puis on rouvre la 1)
      const enteteH = async () => {
        await pg.click('#donnees .sec[data-sec="tr"] > .sechd');
        await pg.waitForTimeout(200);
        const e = await pg.evaluate((VIS) => { const s = document.querySelector('#donnees .sec[data-sec="gc"] > .sechd .sum'); if (!s) return null;
          // (intégration du lot B — le harnais a trouvé : au PC, « Barreaudage vertical · H 1100 (… » était coupé) la hauteur
          // passe EN TÊTE du résumé ; « entier » = la partie « H … », avant « · », se lit en entier (le type peut être coupé
          // par les points de suspension, il se relit dans la rubrique ouverte) — mesuré sur le texte posé, place du « … » comprise
          const t = s.firstChild, k = s.textContent.indexOf(' · '), rs = s.getBoundingClientRect();
          let entier = s.scrollWidth <= s.clientWidth + 1;
          if (!entier && t && t.nodeType === 3 && k > 0) { const r = document.createRange(); r.setStart(t, 0); r.setEnd(t, k); entier = r.getBoundingClientRect().right + 12 <= rs.right; }
          return { texte: s.textContent.replace(/\s+/g, ' ').trim(), vu: s.checkVisibility(VIS), entier }; }, VIS_H);
        await pg.click('#donnees .sec[data-sec="gc"] > .sechd');
        await pg.waitForTimeout(200);
        return e;
      };
      try {
        await pretEcran(pg, { apres: await ouvrir(pg, `${BASE}/${PAGE_GC}?${new URLSearchParams({ nom: `Garde-corps H · ${fmt}`, chantier: 'Essai H' })}`) });
        await calmeH();
        await onglet('donnees');
        // 1. un clic dans H : il se VIDE, « 1 100 » en gris ; quitté sans rien taper (Entrée), « 1 100 » revient, rien ne part
        const h0 = await lireH();
        await toucher(H);
        const h1 = await lireH();
        await pg.keyboard.press('Enter');
        await pg.waitForTimeout(400);
        const h2 = await lireH();
        const e2 = await enteteH();
        verif(`${nom} : « 1 100 » se lit en entier ; un ${tel ? 'appui' : 'clic'} VIDE le champ (« 1 100 » en gris) ; quitté sans rien taper, « 1 100 » revient, sans refus ; l'en-tête commence par « H 1100 »`,
          nu(h0.v) === '1 100' && h0.vu && h0.entier && h1.actif && h1.v === '' && nu(h1.ph) === '1 100' && !h2.actif && nu(h2.v) === '1 100' && nu(h2.ph) === '1 100 par défaut' && !h2.refus
          && !!e2 && e2.vu && e2.entier && /^H 1\s?100 · /.test(e2.texte), JSON.stringify({ h0, h1, h2, e2 }));
        // 2. EFFACÉ exprès (un clic, Retour arrière, Entrée) : vide, « 1 100 par défaut » en gris ; le moteur prend 1 100 mm et le dit
        await toucher(H);
        await pg.keyboard.press('Backspace');
        const h3 = await lireH();
        await pg.keyboard.press('Enter');
        await calmeH();
        const h4 = await lireH();
        const r4 = await resultatH();
        const e4 = await enteteH();
        verif(`${nom} : EFFACÉ (Retour arrière), H reste vide, « 1 100 par défaut » en gris ; le résultat le dit, visible (« Hauteur non saisie : H = 1 100 mm par défaut »), l'en-tête aussi, en tête et entier (« H 1100 (défaut) · … ») ; le calcul prend 1 100 mm (78 %, GC-13), sans refus`,
          h3.v === '' && nu(h3.ph) === '1 100 par défaut' && h4.v === '' && nu(h4.ph) === '1 100 par défaut' && !h4.refus
          && r4.msgs.includes('Hauteur non saisie : H = 1 100 mm par défaut') && /78\s?%/.test(r4.verdict)
          && !!e4 && e4.vu && e4.entier && /^H 1\s?100 \(défaut\) · /.test(e4.texte), JSON.stringify({ h3, h4, r4, e4 }));
        await onglet('resultat');
        await pg.screenshot({ path: path.join(OUT, `site_garde_corps_h_defaut_${fmt}.png`) });
        await onglet('donnees');
        // 3. 0 mm : refusé par le moteur ; puis 1 100 retapé : le calcul revient, sans « (défaut) », le message s'efface
        await pg.fill(H, '0');
        await pg.press(H, 'Enter');
        await calmeH();
        const r5 = await resultatH();
        await pg.fill(H, '1100');
        await pg.press(H, 'Enter');
        await calmeH();
        const h6 = await lireH();
        const r6 = await resultatH();
        const e6 = await enteteH();
        verif(`${nom} : 0 mm est REFUSÉ (« Calcul impossible » — « Refus : hauteur nulle (H = 0 mm) ») ; 1 100 retapé, le calcul revient (78 %, GC-13), l'en-tête redit « H 1100 », sans « (défaut) », le message s'efface`,
          /^Calcul impossible/.test(r5.verdict) && /Refus : hauteur nulle \(H = 0 mm\)/.test(r5.verdict) && nu(h6.v) === '1 100' && /78\s?%/.test(r6.verdict)
          && !r6.msgs.some((x) => /Hauteur non saisie/.test(x)) && !!e6 && /^H 1\s?100 · /.test(e6.texte), JSON.stringify({ r5, h6, r6, e6 }));
        verif(`${nom} : aucune erreur JavaScript`, !pg.erreurs.length, pg.erreurs.join(' | ').slice(0, 300));
      } catch (e) { verif(`${nom} : le parcours va au bout`, false, String(e.message).split('\n')[0]); }
      await cx.close();
    }
  }

  if (!FILTRE || FILTRE === 'poutre') {
    // ---------------------------------------------------------------- la poutre
    await nouvelle('poutre', 'Réalex', 'Étude de la dalle', 'Poutres R+1');
    // (établi compact, deuxième passe) plus de grand verdict : l'état d'une section est l'en-tête de son BLOC
    // (« Données incomplètes », « Conforme », « Non conforme »…), ses taux sont ceux de ses lignes
    const blocs = () => p.evaluate(() => [...document.querySelectorAll('#resultat .et-bloc:not([hidden])')].map((b) => `${b.querySelector('.et-bloc-h .e').textContent} : `
      + [...b.querySelectorAll('.el .pct')].map((x) => x.textContent.replace(/\s+/g, ' ').trim()).join(' ')).join(' | '));
    let v = await blocs();
    // (établi compact) une poutre neuve n'a aucun effort : « Données incomplètes » ; les cinq vérifications et les
    // dispositions sont listées, le tranchant et les étriers « non effectuée »
    const resNeuf = await p.textContent('#resultat');
    verif('poutre neuve : « Données incomplètes », six lignes, le tranchant « non effectuée »',
      v.startsWith('Données incomplètes') && (await p.$$eval('#resultat .el', (e) => e.length)) === 6
      && resNeuf.includes('non effectuée'), v);
    // les efforts de la section A : la flexion et l'effort tranchant entrent en jeu (rubrique « Sections et
    // sollicitations », les rubriques de la poutre ouverte — colonne de gauche compacte : plus d'arborescence)
    const ouvrir = async (k) => {
      if (!(await p.$eval(`#donnees .et-arbre .sec[data-sec="${k}"]`, (x) => x.classList.contains('open')))) await p.click(`#donnees .et-arbre .sec[data-sec="${k}"] > .sechd`);
      await p.waitForTimeout(100);
    };
    await ouvrir('so');
    for (const [ch, x] of [['sections/0/M_inf', '122'], ['sections/0/V', '60']]) {
      await p.fill(`input[data-chemin="${ch}"]`, x);
      await p.press(`input[data-chemin="${ch}"]`, 'Enter');
      await calme();
    }
    v = await blocs();
    const nEl = await p.$$eval('#resultat .el', (e) => e.length);
    const vSaisi = await p.inputValue('input[data-chemin="sections/0/V"]');
    const resEff = await p.textContent('#resultat');
    verif('M = 122 kN·m et V = 60 kN : cinq vérifications et les dispositions, le tranchant et les étriers calculés',
      nEl === 6 && resEff.includes('Effort tranchant') && !resEff.includes('non effectuée') && !v.startsWith('Données incomplètes')
      && (v.match(/\d+\s?%/g) || []).length === 5, `${nEl} lignes, V affiché ${vSaisi} · ${v}`);
    m = await mesure();
    verif('poutre : la coupe est visible et à sa taille', m.svg && m.svg[0] > 200 && m.svg[1] > 300, JSON.stringify(m.svg));
    verif('poutre : rien ne déborde, aucun nom coupé', !m.deborde && !m.coupes.length, m.coupes.join(', '));
    verif('poutre : chaque valeur saisie s\'écrit à l\'encre (efforts M et V compris)', !m.gris.length, m.gris.join(', '));
    await capture('poutre');
    const c = await p.$('#resultat .el[data-calcul]');
    if (c) {
      await c.click();
      await p.waitForTimeout(200);
      verif('poutre : une ligne ouvre le calcul de sa section', await p.isVisible('.flyout.on.calcul .vtab'));
      await capture('poutre_calcul');
      await p.keyboard.press('Escape');
    }
    // (lot 4, E15 — le propriétaire : « on ne doit pas pouvoir encoder les armatures dans la fenêtre de droite ») : le
    // résultat NOMME les barres, sans bouton ; le choix des armatures s'ouvre depuis la rubrique « Armatures », le bouton
    // de la liste de chaque face — le harnais suit : il ouvrait le choix depuis le résultat
    verif('poutre : le résultat ne propose plus de choisir les armatures — il nomme les barres posées (E15)',
      !(await p.$('#resultat [data-pk]')) && (await p.$$eval('#resultat .el .prof > span', (x) => x.filter((e) => /Ø/.test(e.textContent)).length)) >= 2);
    await ouvrir('arm');
    const pk = await p.$('#donnees .et-prop[data-pk="inf-0"]');
    verif('poutre : le bouton de la liste des armatures est dans « Armatures », à côté de « A_s néc. »', !!pk && await pk.isVisible());
    if (pk) {
      await pk.click();
      await p.waitForSelector('.flyout.on.picker .pk-row', { timeout: 60000 });
      verif('poutre : le choix des armatures s\'ouvre depuis « Armatures »', await p.isVisible('.flyout.on.picker'));
      await capture('poutre_armatures');
      await p.keyboard.press('Escape');
    }
    await ouvrir('pt');
    const h = await p.$('input[data-chemin$="/h"], input[data-chemin="h"]');
    if (h) {
      const avant = await blocs();
      await h.fill('60');
      await h.press('Enter');
      await calme();
      verif('poutre : h = 60 cm change le résultat', (await blocs()) !== avant, `${avant} → ${await blocs()}`);
    }
  }

  const avecDessin = new Set();   // les pages des modules qui ont au moins un dessin : leur vignette en est un
  // ---------------------------------------------------------------- chaque module du registre (contrôle commun)
  // Le même contrôle pour TOUS les modules (js/modules.js, écrit depuis le registre) : la note se crée, le moteur
  // démarre, le résultat et le dessin s'affichent à leur taille, rien ne déborde ni n'est coupé, la fenêtre de calcul
  // et le sélecteur s'ouvrent, une saisie recalcule sans erreur et survit au rechargement.
  //   filtre « modules » : tous ; « module:dalle » : celui-là.
  if (!FILTRE || FILTRE === 'modules' || FILTRE.startsWith('module:')) {
    // la liste comme la page la lit : un module JavaScript (toujours en UTF-8), et non le fichier affiché en texte
    await p.goto(`${BASE}/`);
    const MODULES = await p.evaluate(async () => (await import('./js/modules.js')).MODULES);
    verif('modules : les noms sont lus tels que la page les lit (accents intacts)', Object.values(MODULES).every((x) => !/[ÃÂ]/.test(x.nom)),
      Object.values(MODULES).map((x) => x.nom).join(', '));
    const choisis = FILTRE.startsWith('module:') ? [FILTRE.slice(7)] : Object.keys(MODULES);
    verif(`modules : ${choisis.join(', ')} au registre`, choisis.every((k) => MODULES[k]), choisis.filter((k) => !MODULES[k]).join());
    for (const cle of choisis.filter((k) => MODULES[k])) {
      const nom = MODULES[cle].nom;
      await nouvelle(cle, 'Contrôle', 'Tous les modules', `Essai ${nom}`);
      if (await echecEcran(p)) continue;
      if (MODULES[cle].vers) {
        // un module ABSORBÉ par un autre (js/modules.js « vers », construire.REDIRECTIONS ; docs/site/DALLES_FUSION.md
        // § 2.4) : sa page a REDIRIGÉ vers celle du module qui le sert, en gardant l'adresse — le nom et le chantier
        // demandés y sont repris (nouvelle() vient de le vérifier) ; la suite du contrôle commun se joue sur cette page.
        // (L'adresse lue ici est déjà « ?note=… » : l'établi remplace « ?nom=… » par la note qu'il vient de créer.)
        const u = new URL(p.url()), vers = MODULES[cle].vers;
        verif(`${cle} : la page redirige vers celle de « ${vers} » (${MODULES[vers].page}) en gardant l'adresse (la note créée du nom demandé)`,
          u.pathname.endsWith(`/${MODULES[vers].page}`) && !!u.searchParams.get('note') && (await p.inputValue('#nom-note')) === `Essai ${nom}`
          && (await p.evaluate(() => document.body.dataset.module)) === vers, `${u.pathname}${u.search}`);
      }
      // les vues : un dessin porte l'échelle, un tableau jamais ; le module a-t-il un dessin (pour sa vignette) ?
      const vuesLues = await p.$$eval('#stage .view', (vs) => vs.map((v) => ({ svg: !!v.querySelector('.draw > svg'), echelle: !!v.querySelector('.scale') })));
      if (vuesLues.some((v) => v.svg)) avecDessin.add(MODULES[cle].page);
      verif(`${cle} : « à l'échelle » n'est jamais écrit sur un tableau`, vuesLues.every((v) => v.svg || !v.echelle), JSON.stringify(vuesLues));
      const nEl = await p.$$eval('#resultat .el', (e) => e.length);
      const verdictMod = await p.$('#resultat .verdict');
      verif(`${cle} : le résultat s'affiche`, nEl > 0 || !!verdictMod, `${nEl} ligne(s)`);
      // (25/11/2026, le propriétaire : « en bas à droite […] il y a un code couleur. J'aimerais qu'on vire ce cadre-là […] pour
      //  tous les modules ») : plus de pied au cadre Résultat — ni nom du module, ni légende des couleurs, ni « Module à vérifier »
      const cadrePied = await p.evaluate(() => { const r = document.getElementById('resultat');
        return { n: r.querySelectorAll('.pfoot, .legend').length, dit: /Module à vérifier/.test(r.textContent), couleurs: /<\s?95\s?%/.test(r.textContent) && /95\s?[–-]\s?100\s?%/.test(r.textContent) }; });
      verif(`${cle} : plus de cadre au pied du résultat — ni nom du module, ni code couleur, ni « Module à vérifier »`, cadrePied.n === 0 && !cadrePied.dit && !cadrePied.couleurs, JSON.stringify(cadrePied));
      const nVues = await p.$$eval('#vues button', (e) => e.length);
      m = await mesure();
      if (nVues) verif(`${cle} : la vue (dessin ou tableau) est visible et à sa taille`, m.vue && m.vue[0] > 200 && m.vue[1] > 120, JSON.stringify(m.vue));
      verif(`${cle} : rien ne déborde, aucun nom coupé, les valeurs à l'encre, les noms sans chiffres tabulaires`,
        !m.deborde && !m.coupes.length && !m.gris.length && !m.tabulaires.length, [...m.coupes, ...m.gris, ...m.tabulaires].join(', '));
      if (REFONTE_1111.includes(cle) && (await p.evaluate(() => document.body.dataset.etabli)) === 'compact') {
        const lus = await lisibles(p);
        verif(`${cle} : dans chaque rubrique des données, chaque valeur saisie se lit en entier dans son champ ; à droite, chaque comparaison se lit en entier`,
          lus.rubriques > 0 && !lus.champs.length && !lus.cmps.length, JSON.stringify(lus).slice(0, 500));
      }
      await capture(cle);
      const c = await p.$('#resultat [data-calcul]');
      if (c) {
        await c.click();
        await p.waitForTimeout(250);
        verif(`${cle} : une ligne ouvre son calcul détaillé`, await p.isVisible('.flyout.on.calcul'));
        m = await mesure();
        verif(`${cle} : la fenêtre de calcul n'a aucun nom coupé`, !m.coupes.length, m.coupes.join(', '));
        await capture(`${cle}_calcul`);
        await p.keyboard.press('Escape');
      }
      const pk = await p.$('#resultat .prof[data-pk]');
      if (pk) {
        await pk.click();
        await p.waitForSelector('.flyout.on.picker', { timeout: 60000 });
        verif(`${cle} : le sélecteur s'ouvre`, await p.isVisible('.flyout.on.picker .pk-row, .flyout.on.picker .pk-vide'));
        await capture(`${cle}_selecteur`);
        await p.keyboard.press('Escape');
      }
      // une saisie : le premier nombre modifiable du cadre Données, augmenté de 10 %. Sur l'établi compact ce champ peut
      // être dans une rubrique REPLIÉE (la maturité : la rubrique 1 « Béton » n'a que des menus, une date et une heure ;
      // le premier nombre, la température, est dans la rubrique 2) : on l'ouvre d'abord, comme le fait l'ingénieur.
      const champ = await p.$('#donnees input[data-sorte="nombre"]:not([disabled])');
      if (champ) {
        const chemin = await champ.getAttribute('data-chemin');
        const rubrique = await champ.evaluate((e) => { const s = e.closest('#donnees .sec[data-sec]'); return s && !s.classList.contains('open') ? s.dataset.sec : null; });
        if (rubrique) {
          await p.click(`#donnees .sec[data-sec="${rubrique}"] > .sechd`);
          await p.waitForTimeout(150);
          verif(`${cle} : la rubrique repliée qui porte le premier nombre (${chemin}) s'ouvre d'un clic sur son titre, le champ se voit`,
            await champ.evaluate((e) => e.isConnected && e.checkVisibility({ visibilityProperty: true, opacityProperty: true })), rubrique);
        }
        const avant = (await champ.inputValue()).replace(/[\s  ]/g, '').replace(',', '.');
        const x = Number(avant);
        const neuf = Number.isFinite(x) && x !== 0 ? String(Math.round(x * 1.1 * 1000) / 1000).replace('.', ',') : '1';
        await champ.fill(neuf);
        await champ.press('Enter');
        await calme();
        await p.waitForTimeout(150);
        const refus = await p.evaluate(() => { const t = document.getElementById('toast'); return t && !t.hidden && t.classList.contains('erreur') ? t.textContent : ''; });
        const apres = (await p.inputValue(`#donnees input[data-chemin="${chemin}"]`)).replace(/[\s  ]/g, '');
        verif(`${cle} : une saisie (${chemin} = ${neuf}) recalcule sans erreur`, !refus && apres === neuf.replace(/[\s  ]/g, ''), refus || `${avant} → ${apres}`);
        await p.reload();
        await pret();
        await calme();
        const relu = (await p.inputValue(`#donnees input[data-chemin="${chemin}"]`)).replace(/[\s  ]/g, '');
        verif(`${cle} : rechargée, la note garde la saisie`, relu === apres, `${apres} → ${relu}`);
      }
    }
  }

  // ---------------------------------------------------------------- les FORMATS : téléphone et tablettes
  // Chaque module, au téléphone (390 × 844, tactile), en tablette portrait (820 × 1 180), en tablette paysage
  // (1 180 × 820), en petite tablette paysage (1 024 × 768) et au petit portable (1 280 × 800) : chaque cadre atteignable et
  // VISIBLE à sa taille, la toile assez grande, rien qui déborde, aucun nom coupé, la fenêtre de calcul et le sélecteur
  // dans l'écran, le zoom qui grossit le dessin, la légende de chaque vue lisible, le cartouche sans chevauchement.
  // Seuils de la toile (la place offerte au dessin, mesurée à l'écran) : 300 px de large au téléphone (la largeur moins
  // les marges de la feuille : en dessous, un dessin de 1 m de dalle s'écrit en 6 px), 500 × 300 en tablette portrait
  // (la toile y avait 62 px), 600 × 400 en tablette paysage 1 180 (450 px dans la disposition du PC), 500 × 400 à
  // 1 024 × 768, 400 × 400 au petit portable 1 280 × 800 (la disposition du PC, les deux cadres ouverts autour).
  //   filtre « formats » : tous les modules ; « formats:dalle » : celui-là. FORMATS=tel,tablettes,communs,numpy,accueil
  //   (variable d'environnement) n'en joue qu'une partie — pour prouver une correction par mutation sans tout rejouer.
  const PARTIES = (process.env.FORMATS || 'accueil,tel,tablettes,communs,numpy').split(',');
  if (!FILTRE || FILTRE === 'formats' || FILTRE.startsWith('formats:')) {
    await p.goto(`${BASE}/`);
    const MODS = await p.evaluate(async () => (await import('./js/modules.js')).MODULES);
    const choisis = FILTRE.startsWith('formats:') ? [FILTRE.slice(8)] : Object.keys(MODS);
    // le travailleur, vu de la page : le proxy des réponses (proxyTravailleur, en tête du fichier : simuler, retoucher,
    // retarder, et le compte __interceptees)
    // un contrôle qui s'appuie sur le proxy (simuler, retoucher) : KO « proxy inactif » si le proxy n'a vu passer AUCUNE
    // réponse du vrai travailleur (n : le compte lu là où la retouche a joué, ou dans la page courante)
    const verifProxy = async (pg, nom, cond, info, n = null) => {
      const vues = n === null ? await interceptees(pg) : n;
      verif(nom, vues > 0 && cond, vues > 0 ? info : `proxy inactif (aucune réponse du travailleur interceptée) · ${info}`);
    };
    const contexte = async (w, h, tel) => {
      const c = await b.newContext({ viewport: { width: w, height: h }, deviceScaleFactor: 2, isMobile: tel, hasTouch: tel, acceptDownloads: true });
      await c.addInitScript(proxyTravailleur);
      await semerBasePrix(c);                 // (intégration du lot C : le Prix des grues a sa base, comme chez un utilisateur)
      const pg = await c.newPage();
      pg.erreurs = [];
      pg.on('pageerror', (e) => pg.erreurs.push(e.message));
      pg.on('console', (m) => { if (m.type() === 'error') pg.erreurs.push(m.text().slice(0, 300)); });
      pg.requetes = [];
      c.on('request', (r) => pg.requetes.push(r.url()));
      return pg;
    };
    const vis = (pg, s) => pg.evaluate((s) => { const e = document.querySelector(s); return !!e && e.checkVisibility({ visibilityProperty: true, opacityProperty: true }); }, s);
    // (petits chantiers, 10/11/2026) AU DOIGT, 44 px : chaque bouton VU de l'établi (la barre du haut, l'en-tête du téléphone,
    // les onglets, la barre de la toile, les en-têtes des panneaux, les données, le résultat), mesuré à l'écran — sa plus
    // petite dimension. Les rubriques des données sont ouvertes avant (chaque bouton se voit). Rend les fautes.
    const cibles44 = (pg) => pg.evaluate(() => {
      const vu = (e) => e.checkVisibility({ visibilityProperty: true, opacityProperty: true });
      document.querySelectorAll('#donnees .sec:not(.open) > .sechd').forEach((h) => h.click());
      const out = [];
      for (const e of document.querySelectorAll('.top button, .top .btn, .mtop button, .mtop .btn, .mtabs button, .ctool button, .phead button, #donnees button, #donnees .btn, #resultat button, #resultat .btn, .mbar .btn')) {
        if (!vu(e)) continue;
        const r = e.getBoundingClientRect();
        if (r.width < 1 || Math.min(r.width, r.height) >= 43.5) continue;
        out.push(`${(e.className || e.tagName).toString().split(' ')[0] || e.tagName} « ${(e.textContent || e.title || '').trim().slice(0, 16)} » ${Math.round(r.width)}×${Math.round(r.height)}`);
      }
      return out;
    });
    const boite = (pg, s) => pg.evaluate((s) => {
      const e = [...document.querySelectorAll(s)].find((x) => x.checkVisibility({ visibilityProperty: true, opacityProperty: true }));
      if (!e) return null;
      const r = e.getBoundingClientRect();
      return { g: Math.round(r.left), h: Math.round(r.top), l: Math.round(r.width), t: Math.round(r.height), d: Math.round(r.right), b: Math.round(r.bottom), W: innerWidth, H: innerHeight };
    }, s);
    const dansEcran = (r) => r && r.g >= -1 && r.h >= -1 && r.d <= r.W + 1 && r.b <= r.H + 1;
    // ce que l'œil voit, comme mesure() : débordement, noms coupés ; et le contenu de la vue ouverte
    const mesurer = (pg) => pg.evaluate(() => {
      const vis = (e) => e && e.checkVisibility({ visibilityProperty: true, opacityProperty: true });
      const large = (e) => { const r = document.createRange(); r.selectNodeContents(e); return r.getBoundingClientRect().width; };
      // (et les libellés à deux champs par ligne, .row2 : données condensées, 11/2026)
      const coupes = [...document.querySelectorAll('.prof > span:not(.leger), .el .l1 b, .row > label > span:not(.sym), .row2 > label > span, .ni .t, .pk-row .nm, .tile .nm, .rows .seg.full button, .mtabs button, .mbar .btn, .mmenu .mi')]
        .filter(vis).filter((e) => e.scrollWidth > e.clientWidth + 1 || large(e) > e.getBoundingClientRect().width + 0.01).map((e) => e.textContent.trim().slice(0, 40));
      // la grande pastille du verdict : son texte tient dans sa boîte (une pastille comprimée coupait « η »)
      const xl = [...document.querySelectorAll('.verdict .chip.xl')].filter(vis).filter((e) => large(e) > e.getBoundingClientRect().width + 0.5).map((e) => e.textContent);
      return { deborde: document.documentElement.scrollWidth > innerWidth, coupes, xl };
    });
    // la place offerte au dessin (la zone .draw de la vue ouverte) et le dessin lui-même (son viewBox projeté à l'écran)
    const toile = (pg) => pg.evaluate(() => {
      const d = [...document.querySelectorAll('.view.on .draw')].find((e) => e.checkVisibility());
      if (!d) return null;
      const r = d.getBoundingClientRect();
      const svg = d.querySelector(':scope > svg');
      let dessin = null, texte = null;
      if (svg && svg.viewBox && svg.viewBox.baseVal && svg.viewBox.baseVal.width) {
        const m = svg.getScreenCTM(), vb = svg.viewBox.baseVal;
        dessin = [Math.round(vb.width * m.a), Math.round(vb.height * m.d)];
        const t = [...svg.querySelectorAll('text')].map((x) => x.getBoundingClientRect().height).filter((x) => x > 0).sort((a, b) => a - b);
        texte = t.length ? Math.round(t[Math.floor(t.length / 2)] * 10) / 10 : null;
      }
      return { l: Math.round(r.width), t: Math.round(r.height), dessin, texte, svg: !!svg };
    });
    // chaque vue : sa légende visible et entière (ni coupée, ni cachée) ; une vue qui est un tableau MONTRE ses cases
    // (comptées à travers chaque parent qui les rogne : un tableau présent dans la page mais dans une zone de 0 px de
    // haut n'est pas vu)
    const legendes = (pg) => pg.evaluate(async () => {
      const out = [];
      const vu = (e, borne) => {
        let r = e.getBoundingClientRect();
        if (r.width < 1 || r.height < 1 || !e.checkVisibility({ visibilityProperty: true, opacityProperty: true })) return false;
        for (let a = e.parentElement; a && a !== borne.parentElement; a = a.parentElement) {
          if (getComputedStyle(a).overflow === 'visible') continue;
          const p = a.getBoundingClientRect();
          r = { left: Math.max(r.left, p.left), top: Math.max(r.top, p.top), right: Math.min(r.right, p.right), bottom: Math.min(r.bottom, p.bottom) };
          if (r.right - r.left < 1 || r.bottom - r.top < 1) return false;
        }
        return r.bottom > 0 && r.top < innerHeight && r.right > 0 && r.left < innerWidth;
      };
      for (const b of [...document.querySelectorAll('#vues [data-vue]')]) {
        b.click();
        await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
        const l = document.querySelector('.view.on .stitle .leg');
        if (l) {
          const ok = l.checkVisibility({ visibilityProperty: true, opacityProperty: true }) && l.getBoundingClientRect().width > 20
            && l.scrollWidth <= l.clientWidth + 1 && l.scrollHeight <= l.clientHeight + 1;
          if (!ok) out.push(`${b.dataset.vue} : « ${l.textContent.slice(0, 40)} »`);
        }
        const d = [...document.querySelectorAll('.view.on .draw')].find((e) => e.checkVisibility());
        if (d && !d.querySelector(':scope > svg')) {
          // un tableau : ses CASES à l'écran (sa légende et son pied sont dans le même bloc, ils ne prouvent rien) ;
          // un bloc sans tableau (le message d'une note vide, un texte) : ses textes à l'écran
          // un bloc qui COMMENCE par du texte (une méthode rédigée, puis des tableaux plus bas) se juge comme de la prose :
          // son premier tableau peut être sous le pli et se lire en défilant (vue « méthode » du plancher)
          const t0 = document.createTreeWalker(d, NodeFilter.SHOW_TEXT);
          let premier = t0.nextNode();
          while (premier && !premier.data.trim()) premier = t0.nextNode();
          const tableau = !!d.querySelector('td') && !!premier && !!premier.parentElement.closest('table');
          const w = document.createTreeWalker(tableau ? d.querySelector('table') : d, NodeFilter.SHOW_TEXT);
          let total = 0, lus = 0;
          for (let n = w.nextNode(); n; n = w.nextNode()) {
            if (tableau && !n.parentElement.closest('td')) continue;
            if (!n.data.trim()) continue;
            total++;
            const rg = document.createRange(); rg.selectNodeContents(n);
            const r = rg.getBoundingClientRect();
            const boite = { getBoundingClientRect: () => r, checkVisibility: () => n.parentElement.checkVisibility({ visibilityProperty: true, opacityProperty: true }), parentElement: n.parentElement };
            if (vu(boite, d)) lus++;
          }
          // six cases d'un tableau ; trois textes d'un bloc de prose (un long texte se lit en défilant)
          if (lus < Math.min(tableau ? 6 : 3, total) || !total) out.push(`${b.dataset.vue} : contenu invisible (${lus} texte(s) vu(s) sur ${total})`);
        }
      }
      document.querySelector('#vues [data-vue]')?.click();
      return out;
    });
    // la barre de la toile : les vues et le zoom ne passent sous aucun cadre (le point touché est bien dans la barre)
    const barreToile = (pg) => pg.evaluate(() => {
      const f = [];
      for (const e of [document.getElementById('vues'), ...document.querySelectorAll('#zoom button')]) {
        if (!e.checkVisibility({ visibilityProperty: true, opacityProperty: true })) continue;
        const r = e.getBoundingClientRect();
        for (const x of [r.left + 4, (r.left + r.right) / 2, r.right - 4]) {
          const t = document.elementFromPoint(x, (r.top + r.bottom) / 2);
          if (!t || !t.closest('.ctool')) f.push(`${e.id || e.dataset.zoom || e.className} couvert par ${t ? (t.className || t.tagName) : 'rien'}`);
        }
      }
      return [...new Set(f)];
    });
    // le cartouche : ses cases ne se chevauchent pas, l'indice et la date se lisent en entier
    const cartouche = (pg) => pg.evaluate(() => {
      const c = [...document.querySelectorAll('.view.on .cart')].find((e) => e.checkVisibility());
      if (!c) return ['pas de cartouche visible'];
      const cases = [...c.children].filter((e) => e.checkVisibility({ visibilityProperty: true }));
      const fautes = [];
      cases.forEach((e, i) => {
        const r = e.getBoundingClientRect();
        if (i && r.left < cases[i - 1].getBoundingClientRect().right - 0.5) fautes.push(`${e.textContent.trim()} chevauche`);
        if (r.right > c.getBoundingClientRect().right + 0.5) fautes.push(`${e.textContent.trim()} sort du cartouche`);
        for (const x of e.children) if ((e.classList.contains('dt') || e.classList.contains('ind') || x.tagName === 'SPAN') && x.scrollWidth > x.clientWidth + 1) fautes.push(`« ${x.textContent} » coupé`);
      });
      // le nom de la note garde une place lisible (un chantier au nom long le réduisait à « P… »)
      const n0 = cases[0] && cases[0].querySelector('b');
      if (n0 && n0.getBoundingClientRect().width < 60) fautes.push(`la note réduite à ${Math.round(n0.getBoundingClientRect().width)} px`);
      return fautes;
    });
    // le zoom : « + » grossit le dessin (le texte du dessin, lu à l'écran), « ajuster » le remet à sa feuille
    const zoom = async (pg) => {
      // sur la première vue qui est un dessin (un tableau ne se zoome pas : il défile)
      const k = await pg.evaluate(() => { const v = [...document.querySelectorAll('#stage .view')].find((x) => x.querySelector('.draw > svg')); return v ? v.dataset.vue : null; });
      if (!k) return { saute: true };
      // (une page à UNE vue — le Générateur SAF, lot 4 — cache la rangée des vues de l'établi : sa vue est déjà la bonne)
      const vuesVues = await pg.evaluate(() => { const e = document.querySelector('#vues'); return !!e && e.checkVisibility({ visibilityProperty: true, opacityProperty: true }); });
      if (vuesVues) await pg.click(`#vues [data-vue="${k}"]`);
      const lire = () => pg.evaluate(() => { const t = [...document.querySelectorAll('.view.on .draw > svg text')].find((x) => x.getBoundingClientRect().height > 0); return t ? t.getBoundingClientRect().height : document.querySelector('.view.on .draw > svg').getBoundingClientRect().width; });
      const a = await lire();
      await pg.click('#zoom [data-zoom="plus"]'); await pg.click('#zoom [data-zoom="plus"]');
      await pg.waitForTimeout(100);
      const z = await lire();
      const pct = await pg.textContent('#zoom .zpct');
      await pg.click('#zoom [data-zoom="ajuster"]');
      await pg.waitForTimeout(100);
      const r = await lire();
      if (vuesVues) await pg.click('#vues [data-vue]');
      return { a, z, r, pct, ok: z >= a * 1.4 && Math.abs(r - a) < 0.5 };
    };
    // la fenêtre de calcul et le sélecteur s'ouvrent et tiennent dans l'écran
    const volets = async (pg, cle, fmt) => {
      const c = await pg.$('#resultat [data-calcul]');
      if (c) {
        // on touche le NOM de la ligne : la pièce qui s'y choisit (son sélecteur) est une cible de 44 px au doigt, et le
        // milieu de la ligne tombe désormais sur elle (petits chantiers, 10/11/2026)
        const nom = await c.$('.l1 > b');
        await (nom || c).click();
        await pg.waitForTimeout(250);
        const r = await boite(pg, '.flyout.on.calcul');
        verif(`${cle} · ${fmt} : la fenêtre de calcul s'ouvre et tient dans l'écran`, dansEcran(r) && r.l > 280 && r.t > 200, JSON.stringify(r));
        const m = await mesurer(pg);
        verif(`${cle} · ${fmt} : la fenêtre de calcul ne déborde pas`, !m.deborde, JSON.stringify(m));
        if (fmt === 'téléphone') await pg.screenshot({ path: path.join(OUT, `site_${cle}_tel_calcul.png`) });
        await pg.click('.flyout.on [data-fermer]');
        await pg.waitForTimeout(150);
        verif(`${cle} · ${fmt} : la fenêtre de calcul se referme`, !(await vis(pg, '.flyout.on')));
      }
      // (E15, lot 4 : la poutre et les dalles choisissent leurs armatures dans la rubrique « Armatures » — le bouton de la
      //  liste —, jamais dans le résultat : le sélecteur s'ouvre de là, à chaque format ; le harnais suit — il ne
      //  l'ouvrait que depuis le résultat, et les sautait donc)
      let pk = await pg.$('#resultat .prof[data-pk]');
      if (!pk && await pg.$('#donnees .et-prop[data-pk]')) {
        if (fmt === 'téléphone') { await pg.click('.mtabs [data-onglet="donnees"]'); await pg.waitForTimeout(200); }
        if (!(await pg.$eval('#donnees .sec[data-sec="arm"]', (x) => x.classList.contains('open')))) await pg.click('#donnees .sec[data-sec="arm"] > .sechd');
        await pg.waitForTimeout(200);
        pk = await pg.$('#donnees .et-prop[data-pk]');
      }
      if (pk) {
        await pk.click();
        await pg.waitForSelector('.flyout.on.picker', { timeout: 60000 });
        await pg.waitForTimeout(200);
        const r = await boite(pg, '.flyout.on.picker');
        const lignes = await pg.$$eval('.flyout.on.picker .pk-row', (x) => x.filter((e) => e.checkVisibility()).length);
        verif(`${cle} · ${fmt} : le sélecteur s'ouvre et tient dans l'écran`, dansEcran(r) && (lignes > 0 || await vis(pg, '.flyout.on .pk-vide')), JSON.stringify({ ...r, lignes }));
        if (fmt === 'téléphone') await pg.screenshot({ path: path.join(OUT, `site_${cle}_tel_selecteur.png`) });
        await pg.click('.flyout.on [data-fermer]');
        await pg.waitForTimeout(150);
      }
    };
    // une note neuve, par l'accueil (la fenêtre « Nouvelle note » à ce format)
    const neuve = async (pg, cle, fmt) => {
      await pg.goto(`${BASE}/index.html`);
      await pg.click('#ouvrir-nouvelle');
      const mc = await boite(pg, '#nouvelle .mcard');
      verif(`${cle} · ${fmt} : « Nouvelle note » s'ouvre dans l'écran`, dansEcran(mc), JSON.stringify(mc));
      // un chantier au nom long : le fil d'Ariane, l'en-tête du téléphone et le cartouche doivent le tenir (c'est lui qui,
      // en écrasant la case « Note », faisait chevaucher « Note » et « Chantier »)
      const chantier = 'Résidence Les Tilleuls, bâtiment B — phase 2 (logements)', nom = `${MODS[cle].nom} · ${fmt}`;
      await pg.fill('#nn-chantier', chantier); await pg.fill('#nn-nom', nom);
      let m0 = null;
      if (MODS[cle].masque) {
        // un module MASQUÉ (js/modules.js « masque ») n'a plus d'entrée dans « Nouvelle note » : sa page, toujours servie,
        // crée la note depuis l'adresse (js/etabli.js) — le même repli que nouvelle() plus haut
        await pg.goto(`${BASE}/${MODS[cle].page}?${new URLSearchParams({ nom, chantier })}`);
      } else {
        await pg.click(`.mopt[data-module="${cle}"]`);
        m0 = await montage(pg);
        await Promise.all([pg.waitForNavigation(), pg.click('#nn-creer')]);
      }
      await pretEcran(pg, { apres: m0 });
      const ko = await echecEcran(pg);
      verif(`${cle} · ${fmt} : le moteur démarre`, !ko, ko);
      return !ko;
    };

    // « Reprendre » compacte : six notes semées dans ce navigateur, puis le bloc MESURÉ à l'écran. Les grandes cartes de la
    // maquette (vignette de 150 px au-dessus du nom) prenaient ~460 px au PC pour six notes ; le bureau les a voulues
    // « deux fois plus petites et plus élégantes ».
    const reprendre = async (pg) => {
      await pg.evaluate((mods) => {
        const notes = {}, t = Date.now();
        const svg = '<svg viewBox="0 0 100 60" xmlns="http://www.w3.org/2000/svg"><rect x="6" y="22" width="88" height="16" fill="none" stroke="#7a8699"/></svg>';
        mods.slice(0, 6).forEach((m, i) => {
          const id = `reprendre-${i}`;
          notes[id] = { id, module: m, nom: `Note ${i + 1} — un nom assez long pour devoir être coupé`, chantier: 'Résidence Les Tilleuls, bâtiment B', dossier: 'Phase 2',
            indice: '', cree: t - i * 6e4, modifie: t - i * 6e4, etat: null, resume: { taux: 63.7 + 7 * i, niveau: 'ok' }, vignette: svg };
        });
        localStorage.setItem('stab.notes.v1', JSON.stringify(notes));
      }, Object.keys(MODS));
      await pg.reload();
      await pg.waitForTimeout(300);
      return pg.evaluate(() => {
        const vu = (e) => e.checkVisibility({ visibilityProperty: true, opacityProperty: true });
        const cs = [...document.querySelectorAll('#recentes .rcard')];
        const bloc = document.getElementById('recentes').getBoundingClientRect();
        const r = (e) => e.getBoundingClientRect();
        return {
          n: cs.length,
          h: Math.max(...cs.map((c) => Math.round(r(c).height))),
          bloc: Math.round(bloc.height),
          // les cartes ENTIÈREMENT visibles, sur combien de lignes et de colonnes
          lignes: new Set(cs.filter((c) => r(c).right <= innerWidth + 0.5).map((c) => Math.round(r(c).top))).size,
          colonnes: new Set(cs.filter((c) => r(c).right <= innerWidth + 0.5).map((c) => Math.round(r(c).left))).size,
          // la vignette à gauche, moins de la moitié de la carte ; le nom, la pastille et le ✕ dans la carte
          gauche: cs.every((c) => { const t = r(c.querySelector('.thumb')), k = r(c); return t.left - k.left < 2 && t.width < k.width / 2 && vu(c.querySelector('.thumb svg')); }),
          dedans: cs.every((c) => ['.t', '.chip', '.supp'].every((s) => { const e = c.querySelector(s), a = r(e), k = r(c); return vu(e) && a.right <= k.right + 0.5 && a.bottom <= k.bottom + 0.5; })),
          deborde: document.documentElement.scrollWidth > innerWidth,
        };
      });
    };
    if (PARTIES.includes('accueil')) {
      for (const [fmt, w, h, tel, hmax, cols, lignes, blocmax] of [['PC', 1440, 900, false, 76, 3, 2, 165], ['tablette', 820, 1180, false, 76, 2, 3, 250],
        ['téléphone', 390, 844, true, 66, 1, 2, 150]]) {
        const g = await contexte(w, h, tel);
        await g.goto(`${BASE}/index.html`);
        const q = await reprendre(g);
        verif(`accueil · ${fmt} : « Reprendre » compacte — des cartes basses (≤ ${hmax} px), la vignette à gauche, ${cols} par ligne, le bloc ≤ ${blocmax} px`,
          q.n === 6 && q.h <= hmax && q.colonnes === cols && q.lignes === lignes && q.bloc <= blocmax && q.gauche && q.dedans && !q.deborde, JSON.stringify(q));
        await g.screenshot({ path: path.join(OUT, `site_accueil_reprendre_${fmt === 'téléphone' ? 'tel' : fmt.toLowerCase()}.png`) });
        verif(`accueil · ${fmt} : « Reprendre » sans erreur JavaScript`, !g.erreurs.length, g.erreurs.join(' | ').slice(0, 300));
        await g.context().close();
      }
    }

    // ------------------------------------------------ l'accueil au téléphone
    if (PARTIES.includes('accueil')) {
      const t = await contexte(390, 844, true);
      await t.goto(`${BASE}/index.html`);
      await t.waitForTimeout(300);
      const acc = { mhead: await boite(t, '.mhead'), mnav: await boite(t, '.mnav'), bouton: await boite(t, '#ouvrir-nouvelle'), rail: await vis(t, '.nav') };
      const m = await mesurer(t);
      verif('accueil · téléphone : l\'en-tête en haut, les cinq entrées en bas, « Nouvelle note » à la taille du doigt, rien ne déborde',
        acc.mhead && acc.mhead.h === 0 && acc.mnav && acc.mnav.b === acc.mnav.H && (await t.$$eval('.mnav a', (x) => x.length)) === 5 && acc.bouton && acc.bouton.t >= 44
        && !acc.rail && !m.deborde && !m.coupes.length, JSON.stringify({ ...acc, ...m }));
      await t.screenshot({ path: path.join(OUT, 'site_accueil_tel.png') });
      await t.click('.mnav [data-modules]');
      await t.waitForTimeout(200);
      const mp = await boite(t, '.modpanel');
      verif('accueil · téléphone : « Modules » ouvre le volet des modules dans l\'écran', dansEcran(mp) && mp.g === 0, JSON.stringify(mp));
      await t.context().close();
    }

    for (const cle of choisis.filter((k) => MODS[k])) {
      // ------------------------------------------------ le téléphone
      const t = await contexte(390, 844, true);
      if (PARTIES.includes('tel') && await neuve(t, cle, 'téléphone')) {
        const fixe = async () => ({ mtop: await boite(t, '.mtop'), mtabs: await boite(t, '.mtabs'), mbar: await boite(t, '.mbar') });
        // l'établi compact (construire.ETABLI_COMPACT, finalisé) : trois cadres comme les autres modules — « Données »
        // montre l'élément ouvert ET ses rubriques (le panneau de gauche ; colonne compacte, la poutre et la dalle —
        // docs/site/DALLES_FUSION.md § 1 : la LIGNE de l'élément dans l'en-tête du panneau, les rubriques dessous),
        // « Résultat » le résultat seul. La ligne est exigée dès que la page en a l'emplacement (.et-elt, construire.compact) :
        // un script qui ne l'y poserait pas rougit ici.
        const compactTel = await t.evaluate(() => document.body.dataset.etabli === 'compact');
        const ligneTel = await t.evaluate(() => !!document.querySelector('.panel.left .phead .et-elt'));
        const ONGLETS = compactTel
          ? [['donnees', '.panel.left', ['.canvas', '.panel.right'], ['#donnees .et-arbre', '#donnees .et-arbre .sec.open', ...(ligneTel ? ['.panel.left .phead .et-elt .et-elsel'] : [])]],
            ['dessin', '.canvas', ['.panel.left', '.panel.right'], []],
            // (intégration du lot C, le harnais suit) le Prix des grues n'a pas de liste d'éléments : son résultat est le total
            // de la grue ouverte (.pg-res) — vu depuis que sa base est semée (semerBasePrix) ; les autres, leur ligne .el
            ['resultat', '.panel.right', ['.canvas', '.panel.left'], ['#resultat :is(.el, .pg-res)']]]
          : [['donnees', '.panel.left', ['.canvas', '.panel.right'], []], ['dessin', '.canvas', ['.panel.left', '.panel.right'], []],
            ['resultat', '.panel.right', ['.canvas', '.panel.left'], []]];
        for (const [onglet, cadre, autres, aussi] of ONGLETS) {
         try {
          await t.click(`.mtabs [data-onglet="${onglet}"]`);
          await t.waitForTimeout(250);
          const r = await boite(t, cadre);
          const caches = [], manquent = [];
          for (const a of autres) if (await vis(t, a)) caches.push(a);
          for (const a of aussi) if (!(await vis(t, a))) manquent.push(a);
          verif(`${cle} · téléphone : l'onglet ${onglet} montre son cadre, sur toute la largeur, et lui seul${aussi.length ? ` (avec ${aussi.join(', ')})` : ''}`,
            r && r.l >= 370 && r.t >= 200 && !caches.length && !manquent.length, JSON.stringify({ r, caches, manquent }));
          const c44 = await cibles44(t);
          await t.waitForTimeout(150);
          verif(`${cle} · téléphone · ${onglet} : chaque bouton vu à 44 px au moins au doigt`, !c44.length, c44.slice(0, 6).join(' · '));
          const m = await mesurer(t);
          verif(`${cle} · téléphone · ${onglet} : rien ne déborde, aucun nom coupé`, !m.deborde && !m.coupes.length && !m.xl.length, JSON.stringify(m));
          await t.screenshot({ path: path.join(OUT, `site_${cle}_tel_${onglet}.png`) });
          // l'en-tête et les onglets restent en haut, la barre en bas, même la page défilée
          await t.evaluate(() => scrollTo(0, 700));
          await t.waitForTimeout(120);
          const f = await fixe();
          verif(`${cle} · téléphone · ${onglet} : l'en-tête et les onglets restent en haut, la barre en bas (page défilée)`,
            f.mtop && f.mtop.h === 0 && f.mtabs && f.mtabs.h >= f.mtop.b - 1 && f.mtabs.h <= f.mtop.b + 1 && f.mbar && f.mbar.b === f.mbar.H, JSON.stringify(f));
          await t.evaluate(() => scrollTo(0, 0));
          if (onglet === 'donnees') {
            // des champs en 16 px au moins (sinon iOS agrandit la page au toucher), des cibles de 36 px au moins (et le nom de
            // l'élément, un champ de l'en-tête des données : colonne compacte)
            const petits = await t.$$eval('#donnees input:not([type=checkbox]):not([type=file]), #donnees select, #donnees textarea, .panel.left .phead input',
              (x) => x.filter((e) => e.checkVisibility()).filter((e) => parseFloat(getComputedStyle(e).fontSize) < 16).map((e) => `${e.dataset.chemin} ${getComputedStyle(e).fontSize}`));
            verif(`${cle} · téléphone : chaque champ s'écrit en 16 px au moins`, !petits.length, petits.slice(0, 4).join(', '));
            const lg = await ligneElement(t, 44);
            if (lg) {
              // (colonne compacte : la poutre, la dalle) la LIGNE de l'élément dans l'en-tête des données — une rangée, chaque
              // bouton à 44 px au doigt (40 avant les petits chantiers du 10/11/2026 : le harnais SUIT) ; sa liste s'ouvre dans
              // l'écran, chaque entrée atteinte ; un appui sur le nom y pose le curseur sans quitter l'onglet, Échap rend
              // l'ancien nom (R1 : renommer, ouvrir, ajouter au téléphone aussi)
              verif(`${cle} · téléphone : la ligne de l'élément tient dans l'en-tête des données (une rangée, rien ne déborde ni ne se chevauche, le nom entier), chaque bouton à 44 px au doigt`,
                !lg.fautes.length && lg.nomEntier, JSON.stringify(lg));
              const mn = await listeElement(t, true);
              await t.screenshot({ path: path.join(OUT, `site_${cle}_tel_ligne_element.png`) });
              await t.tap(`${LISTE_ELT} [data-menu]`);
              await t.waitForTimeout(150);
              const ferme = await t.$eval(`${LISTE_ELT} .et-mn-l`, (x) => x.hidden);
              verif(`${cle} · téléphone : la liste des éléments s'ouvre dans l'écran (l'ouvert coché, « Ajouter … »), chaque entrée atteinte, à 44 px au doigt ; le chevron la referme`,
                mn.vu && mn.ouvert && mn.dedans && mn.touche && /\*$/.test(mn.items) && /^Ajouter /.test(mn.ajouter) && mn.hMin >= 44 && ferme, JSON.stringify({ ...mn, ferme }));
              const NOM = '.panel.left .phead .et-elt input.et-elt-nom';
              const avant = await t.$eval(NOM, (x) => x.value);
              await t.tap(NOM);
              await t.waitForTimeout(200);
              const foc = await t.evaluate((s) => { const a = document.activeElement, r = a.getBoundingClientRect();
                return { champ: a.matches(s), onglet: document.querySelector('.bench').dataset.tab, dansEcran: r.top >= 0 && r.bottom <= innerHeight && r.left >= 0 && r.right <= innerWidth,
                  police: getComputedStyle(a).fontSize }; }, NOM);
              await t.keyboard.type('x');
              await t.keyboard.press('Escape');
              await t.waitForTimeout(200);
              const rendu = await t.$eval(NOM, (x) => ({ valeur: x.value, focus: document.activeElement === x }));
              verif(`${cle} · téléphone : un appui sur le nom y pose le curseur sans quitter l'onglet Données (16 px : pas d'agrandissement) ; Échap rend « ${avant} »`,
                foc.champ && foc.onglet === 'donnees' && foc.dansEcran && parseFloat(foc.police) >= 16 && rendu.valeur === avant && !rendu.focus, JSON.stringify({ foc, rendu }));
            }
            if (await t.$('#et-bibliotheque')) {
              // la bibliothèque de la note au téléphone : l'entrée du menu ⋯ ouvre une feuille plein écran, qui se referme
              await t.click('#menu-m');
              await t.click('#mmenu [data-action="bibliotheque"]');
              await t.waitForFunction(() => { const p = document.getElementById('et-bibliotheque'); return p && !p.hidden && p.querySelector('#bib-corps').getAttribute('aria-busy') === 'false' && p.querySelector('.bib-val'); }, null, { timeout: 60000 });
              await t.waitForTimeout(250);
              const pb = await boite(t, '#et-bibliotheque .et-bib-c');
              const mb = await mesurer(t);
              verif(`${cle} · téléphone : « Bibliothèque » (menu ⋯) ouvre une feuille plein écran, rien ne déborde`, pb && pb.l === pb.W && pb.t >= pb.H - 1 && !mb.deborde, JSON.stringify({ pb, mb }));
              await t.screenshot({ path: path.join(OUT, `site_${cle}_tel_bibliotheque.png`) });
              await t.click('#et-bibliotheque [data-fermer-bibliotheque]');
              await t.waitForTimeout(150);
              verif(`${cle} · téléphone : la bibliothèque se referme`, await t.$eval('#et-bibliotheque', (x) => x.hidden));
            }
          }
          const cibles = await t.evaluate(() => {
            // (et celles de l'établi compact : la ligne de l'élément en tête des données — le nom, la liste, copier, supprimer —,
            // les menus, les pièces, les barres d'un cadre, les blocs et la liste de contrôle des résultats)
            const s = '.mtop button, .mtop a.btn, .mtabs button, .mbar .btn, #vues button, .zoom button, .sechd, .ni, .nl-add, #donnees .seg button, #donnees .field, .case, .addrow, .moins, .elements .ni.on .x, #resultat .el, #resultat .prof[data-pk]'
              + ', .et-elt-nom, .et-elt-b, .et-mn-b, .et-mn-l button, .et-tag, .et-dep, .et-add, .et-ret, .et-prop, .et-barres .b, .et-large, .et-sec-pick, .et-hist, .et-bloc-t, .et-tout, .et-just, .et-obs';
            const tous = [...document.querySelectorAll(s)].filter((e) => e.checkVisibility({ visibilityProperty: true, opacityProperty: true }));
            return tous.filter((e) => { const r = e.getBoundingClientRect(); return Math.min(r.width, r.height) < 35.5; })
              .map((e) => `${e.className || e.tagName} ${Math.round(e.getBoundingClientRect().width)}×${Math.round(e.getBoundingClientRect().height)}`);
          });
          verif(`${cle} · téléphone · ${onglet} : les cibles des briques communes font 36 px au moins`, !cibles.length, cibles.slice(0, 4).join(', '));
          if (onglet === 'dessin') {
            const tl = await toile(t);
            verif(`${cle} · téléphone : la toile offre 300 px de large au moins au dessin`, tl && tl.l >= 300, JSON.stringify(tl));
            const lg = await legendes(t);
            verif(`${cle} · téléphone : la légende de chaque vue se lit en entier, le contenu de chaque tableau se voit`, !lg.length, lg.join(' | '));
            const bt = await barreToile(t);
            verif(`${cle} · téléphone : la barre de la toile (vues, zoom) n'est couverte par rien`, !bt.length, bt.join(', '));
            const z = await zoom(t);
            if (!z.saute) verif(`${cle} · téléphone : « + » grossit le dessin, « ajuster » le remet`, z.ok, JSON.stringify(z));
            // le plein écran : la vue couvre l'écran
            await t.click('#zoom [data-plein]');
            await t.waitForTimeout(250);
            const pe = await boite(t, '.canvas');
            const fe = await boite(t, '.view.on .sheet');
            verif(`${cle} · téléphone : le plein écran donne l'écran entier à la vue`, pe && pe.g === 0 && pe.h === 0 && pe.l === pe.W && pe.t === pe.H && fe && fe.t > pe.H * 0.6,
              JSON.stringify({ pe, fe }));
            await t.screenshot({ path: path.join(OUT, `site_${cle}_tel_plein.png`) });
            await t.click('#zoom [data-plein]');
            await t.waitForTimeout(150);
            verif(`${cle} · téléphone : le plein écran se quitte`, !(await t.evaluate(() => document.querySelector('.bench').classList.contains('plein'))));
          }
          if (onglet === 'resultat') await volets(t, cle, 'téléphone');
         } catch (e) { verif(`${cle} · téléphone · ${onglet} : le parcours va au bout`, false, String(e.message).split('\n')[0]); await t.keyboard.press('Escape'); }
        }
        // le menu des actions : il s'ouvre, tient dans l'écran, et se referme
        await t.click('#menu-m');
        const mm = await boite(t, '#mmenu');
        verif(`${cle} · téléphone : le menu des actions s'ouvre dans l'écran`, dansEcran(mm) && (await t.$$eval('#mmenu .mi', (x) => x.filter((e) => e.checkVisibility()).length)) >= 6, JSON.stringify(mm));
        await t.click('.mtabs [data-onglet="donnees"]');
        verif(`${cle} · téléphone : un geste ailleurs referme le menu`, !(await vis(t, '#mmenu')));
        verif(`${cle} · téléphone : aucune erreur JavaScript`, !t.erreurs.length, t.erreurs.join(' | ').slice(0, 300));
      }
      await t.context().close();

      // ------------------------------------------------ les tablettes (une seule note, la fenêtre change de taille)
      const g = await contexte(820, 1180, false);
      if (PARTIES.includes('tablettes') && await neuve(g, cle, 'tablette portrait')) {
        for (const [fmt, w, h, seuil, nom] of [['tablette portrait', 820, 1180, [500, 300], 'tab_portrait'], ['tablette paysage', 1180, 820, [600, 400], 'tab_paysage'],
          ['petite tablette paysage', 1024, 768, [500, 400], 'tab_paysage_1024'], ['petit portable', 1280, 800, [400, 400], 'portable_1280']]) {
         try {
          await g.setViewportSize({ width: w, height: h });
          await g.waitForTimeout(400);
          const cadres = { donnees: await boite(g, '.panel.left'), resultat: await boite(g, '.panel.right'), toile: await boite(g, '.canvas') };
          verif(`${cle} · ${fmt} : les données, le résultat et la toile sont visibles ensemble, chacun à sa taille`,
            Object.values(cadres).every((r) => r && r.l >= 280 && r.t >= 240 && dansEcran(r)), JSON.stringify(cadres));
          const tl = await toile(g);
          verif(`${cle} · ${fmt} : la toile offre ${seuil[0]} × ${seuil[1]} px au moins au dessin`, tl && tl.l >= seuil[0] && tl.t >= seuil[1], JSON.stringify(tl));
          // la barre du haut : rien ne s'y chevauche (« Brouillon » passait sous le nom de la note)
          const haut = await g.evaluate(() => {
            const els = [...document.querySelectorAll('.top > *, .top .crumbs > *')].filter((e) => !e.classList.contains('crumbs') && !e.classList.contains('spacer')
              && e.checkVisibility({ visibilityProperty: true, opacityProperty: true })).map((e) => ({ n: (e.id || e.className || e.tagName).toString().slice(0, 20), r: e.getBoundingClientRect() }));
            const f = [];
            for (let i = 0; i < els.length; i++) for (let j = i + 1; j < els.length; j++) {
              const a = els[i].r, b = els[j].r;
              if (a.left < b.right - 0.5 && b.left < a.right - 0.5 && a.top < b.bottom && b.top < a.bottom) f.push(`${els[i].n} / ${els[j].n}`);
            }
            const top = document.querySelector('.top').getBoundingClientRect();
            els.forEach((e) => { if (e.r.right > top.right + 0.5) f.push(`${e.n} sort de la barre`); });
            // le nom de la note, trop long pour sa place : il finit par « … », jamais coupé au milieu d'une lettre
            const nn = document.getElementById('nom-note');
            if (nn.scrollWidth > nn.clientWidth + 1 && getComputedStyle(nn).textOverflow !== 'ellipsis') f.push('nom de la note coupé net (sans « … »)');
            return f;
          });
          verif(`${cle} · ${fmt} : la barre du haut ne se chevauche pas`, !haut.length, haut.join(', '));
          if (w < 1200) {
            const c44 = await cibles44(g);
            await g.waitForTimeout(150);
            verif(`${cle} · ${fmt} : chaque bouton vu de l'établi à 44 px au moins au doigt`, !c44.length, c44.slice(0, 6).join(' · '));
          }
          const ca = await cartouche(g);
          verif(`${cle} · ${fmt} : le cartouche ne se chevauche pas, l'indice et la date se lisent`, !ca.length, ca.join(', '));
          if (nom === 'portable_1280') {
            // le cadre le plus étroit (304 px) : chaque section des données ouverte, chaque champ mesuré
            await g.evaluate(() => document.querySelectorAll('#donnees .sec:not(.open) > .sechd').forEach((h) => h.click()));
            await g.waitForTimeout(200);
          }
          const m = await mesurer(g);
          verif(`${cle} · ${fmt} : rien ne déborde, aucun nom coupé, la pastille du verdict entière`, !m.deborde && !m.coupes.length && !m.xl.length, JSON.stringify(m));
          const lgT = await ligneElement(g);
          if (lgT) {
            // (colonne compacte : la poutre, la dalle) la LIGNE de l'élément tient dans l'en-tête des données à ce format ; sa
            // liste s'ouvre dans l'écran, chaque entrée atteinte, et Échap la referme
            const mn = await listeElement(g);
            await g.keyboard.press('Escape');
            await g.waitForTimeout(100);
            const ferme = await g.$eval(`${LISTE_ELT} .et-mn-l`, (x) => x.hidden);
            verif(`${cle} · ${fmt} : la ligne de l'élément tient dans l'en-tête des données (une rangée, rien ne déborde ni ne se chevauche, le nom entier) ; sa liste s'ouvre dans l'écran, chaque entrée atteinte ; Échap la referme`,
              !lgT.fautes.length && lgT.nomEntier && mn.vu && mn.dedans && mn.touche && ferme, JSON.stringify({ lgT, mn, ferme }));
          }
          // une comparaison longue à côté de la grande pastille (soudures, pleine pénétration) : elle ne la comprime pas
          const xl = await g.evaluate(() => {
            const gv = document.querySelector('.verdict .gov'), c = document.querySelector('.verdict .chip.xl');
            if (!gv || !c || !c.checkVisibility()) return null;
            const ajout = document.createTextNode(' · σ⊥ = 218,5 N/mm² ≤ 0,9·fu/γM2 = 259,2 N/mm² (pleine pénétration, métal de base)');
            gv.appendChild(ajout);
            const r = document.createRange(); r.selectNodeContents(c);
            const out = { texte: Math.round(r.getBoundingClientRect().width), boite: Math.round(c.getBoundingClientRect().width) };
            ajout.remove();
            return out;
          });
          if (xl) verif(`${cle} · ${fmt} : une comparaison longue ne comprime pas la grande pastille du verdict`, xl.texte <= xl.boite + 0.5, JSON.stringify(xl));
          const lg = await legendes(g);
          verif(`${cle} · ${fmt} : la légende de chaque vue se lit en entier, le contenu de chaque tableau se voit`, !lg.length, lg.join(' | '));
          const bt = await barreToile(g);
          verif(`${cle} · ${fmt} : la barre de la toile (vues, zoom) n'est couverte par rien`, !bt.length, bt.join(', '));
          await g.screenshot({ path: path.join(OUT, `site_${cle}_${nom}.png`) });
          const z = await zoom(g);
          if (!z.saute) verif(`${cle} · ${fmt} : « + » grossit le dessin, « ajuster » le remet`, z.ok, JSON.stringify(z));
          await volets(g, cle, fmt);
         } catch (e) { verif(`${cle} · ${fmt} : le parcours va au bout`, false, String(e.message).split('\n')[0]); await g.keyboard.press('Escape'); }
        }
        // un nom d'élément long : ce sont ses dernières lettres qui cèdent, jamais ce qui le suit — les dimensions de
        // l'intitulé de la liste ; ou (colonne de gauche compacte : la poutre, la dalle) dans la LIGNE de l'élément, en tête
        // des données, la liste, copier, supprimer, Annuler, Rétablir, entiers dans l'en-tête, et dans la tête des
        // résultats, les dimensions sous le nom
        await g.setViewportSize({ width: 820, height: 1180 });
        await g.waitForTimeout(300);
        const LONG = 'Poutre de rive très longue du bâtiment B, file 12 à 18, niveau +3';
        // (colonne compacte : 58 caractères — la dalle borne un nom à 60, AP.NOM_MAX, et refuse au-delà ; un nom refusé ne
        // prouverait rien ici : le contrôle exige qu'il soit pris, et qu'il ne tienne pas dans l'en-tête)
        const LONG_LIGNE = 'Élément de rive très long du bâtiment B, file 12 à 18, N+3';
        const nomLigne = '.panel.left .phead .et-elt input.et-elt-nom';
        if (await g.$(nomLigne)) {
          await g.fill(nomLigne, LONG_LIGNE);
          await g.press(nomLigne, 'Enter');
          await g.waitForFunction(() => !document.querySelector('.calcule.on'), null, { timeout: 60000 });
          await g.waitForTimeout(150);
          const lgL = await ligneElement(g);
          const ln = await g.evaluate((s) => {
            // (un texte qui ne tient pas finit par « … » — text-overflow, hors du focus pour un champ —, jamais coupé net)
            const cede = (e) => e.scrollWidth <= e.clientWidth + 1 || getComputedStyle(e).textOverflow === 'ellipsis';
            const n = document.querySelector(s), rp = document.querySelector('#resultat .et-rp');
            const champ = { valeur: n.value, champ: cede(n), champTient: n.scrollWidth <= n.clientWidth + 1 };
            // (intégration du lot C, le harnais suit) le Prix des grues n'a pas de tête « nom + dimensions » au résultat (.et-rp) :
            // son résultat est le total de la grue ouverte. Vu depuis que sa base est semée ; le contrôle y lit la ligne seule
            if (!rp) return { ...champ, tete: false };
            const b = rp.querySelector('b'), d = rp.querySelector('span');
            const rr = rp.getBoundingClientRect(), rb = b.getBoundingClientRect(), rd = d.getBoundingClientRect();
            return { ...champ, tete: true, titre: b.textContent, titreCede: cede(b) && rb.right <= rr.right + 0.5,
              dims: d.textContent, entieres: d.scrollWidth <= d.clientWidth + 1 && rd.right <= rr.right + 0.5 && rd.left >= rr.left - 0.5 && rd.width > 20 };
          }, nomLigne);
          // (le Prix des grues borne aussi le repère d'une grue à 20 caractères, en silence — prix_grues.REPERE_MAX : le nom pris
          // est le début du nom long, encore trop long pour la ligne ; ce qui est contrôlé, c'est qu'il y cède)
          const sansTete = cle === 'prix_grues';
          verif(`${cle} · tablette portrait : un nom long cède (« … ») dans la ligne de l'élément${sansTete ? '' : ' et la tête des résultats'} ; la liste, copier, supprimer, Annuler, Rétablir restent entiers dans l'en-tête${sansTete ? '' : ', les dimensions entières'}`,
            lgL && !lgL.fautes.length && (sansTete ? ln.valeur.length >= 15 && LONG_LIGNE.startsWith(ln.valeur) : ln.valeur === LONG_LIGNE) && !ln.champTient && ln.champ
            && (sansTete ? !ln.tete : ln.tete && ln.titre === LONG_LIGNE && ln.titreCede && ln.entieres), JSON.stringify({ lgL, ln }));
        }
        // le champ du nom de l'élément (établi ordinaire) : celui dont la valeur ouvre l'intitulé de l'élément ouvert de la
        // liste, ses dimensions à sa suite
        const champNom = await g.evaluate(() => {
          const t = document.querySelector('.ni.on .t');
          if (!t || ![...t.children].some((e) => e.tagName === 'SPAN' && !e.classList.contains('nom'))) return null;
          const surLaLigne = t.querySelector('input[data-chemin]');
          if (surLaLigne) return surLaLigne.dataset.chemin;
          const intitule = t.textContent.trim();
          const c = [...document.querySelectorAll('#donnees input[data-sorte="texte"]')].filter((e) => e.value.trim() && intitule.startsWith(e.value.trim()))
            .sort((a, b) => b.value.length - a.value.length)[0];
          return c ? c.dataset.chemin : null;
        });
        if (champNom) {
          // un établi en accordéon : la rubrique du champ s'ouvre d'abord, par son en-tête
          const rub = await g.evaluate((c) => {
            const s = document.querySelector(`#donnees input[data-chemin="${c}"]`)?.closest('#donnees .sec[data-sec]');
            return s && !s.classList.contains('open') ? s.dataset.sec : null;
          }, champNom);
          if (rub) { await g.click(`#donnees .sec[data-sec="${rub}"] > .sechd`); await g.waitForTimeout(150); }
          const sNom = `#donnees input[data-chemin="${champNom}"]`;
          await g.fill(sNom, LONG);
          await g.press(sNom, 'Enter');
          await g.waitForFunction(() => !document.querySelector('.calcule.on'), null, { timeout: 60000 });
          await g.waitForTimeout(150);
          // les dimensions (le dernier <span> de l'intitulé) entières et dans leur ligne ; le nom, lui, peut céder
          const ni = await g.evaluate(() => {
            const t = document.querySelector('.ni.on .t');
            const d = [...t.children].filter((e) => e.tagName === 'SPAN' && !e.classList.contains('nom')).pop();
            const rt = t.getBoundingClientRect(), rd = d.getBoundingClientRect();
            return { dims: d.textContent, entieres: d.scrollWidth <= d.clientWidth + 1 && rd.right <= rt.right + 0.5 && rd.left >= rt.left - 0.5, largeur: Math.round(rd.width) };
          });
          verif(`${cle} · tablette portrait : un nom long se coupe, les dimensions restent entières`, ni.entieres && ni.largeur > 20, JSON.stringify(ni));
        }
        verif(`${cle} · tablettes : aucune erreur JavaScript`, !g.erreurs.length, g.erreurs.join(' | ').slice(0, 300));
      }
      await g.context().close();
    }

    // « Ajouter » un élément : le bouton des données ou de la liste — ou (colonne de gauche compacte : la poutre, la dalle)
    // l'entrée « Ajouter … » de la liste des éléments, un menu de la ligne de l'élément en tête des données (l'ouvrir
    // d'abord) ; le nombre d'éléments de la note : la liste, ou cette ligne (data-elements)
    const ajouterElement = async (pg) => {
      if (await pg.$(`${LISTE_ELT} [data-ajouter]`)) {
        await pg.click(`${LISTE_ELT} [data-menu]`);
        await pg.click(`${LISTE_ELT} .et-mn-l [data-ajouter]`);
      } else await pg.click('#donnees [data-ajouter], #liste [data-ajouter]');
    };
    const nElements = (pg) => pg.evaluate(() => { const l = document.querySelector('.panel.left .phead .et-elt .et-elsel[data-elements]');
      return l ? +l.dataset.elements : document.querySelectorAll('.elements .ni').length; });
    // ------------------------------------------------ les gestes communs, une fois (tablette portrait)
    if (PARTIES.includes('communs') && (choisis.includes('soudures') || choisis.includes('poutre'))) {
      const g = await contexte(820, 1180, false);
      // une feuille qui met les en-têtes de tableau en capitales (la charte le fait ; soudures.css le défait pour les
      // siens) : posée AVANT l'affichage, comme une feuille de module
      await g.context().addInitScript(() => document.addEventListener('DOMContentLoaded', () => {
        const st = document.createElement('style');
        st.textContent = '.vtab th { text-transform: uppercase !important; }';
        document.head.appendChild(st);
      }));
      const cle = choisis.includes('soudures') ? 'soudures' : 'poutre';
      if (await neuve(g, cle, 'gestes communs')) {
        // les lettres grecques d'un en-tête en capitales gardent leur casse : l'œil (innerText applique la casse) doit
        // lire η, σ, τ là où le texte porte η, σ, τ
        const grec = await g.evaluate(async () => {
          const out = { vus: 0, fautes: [] };
          for (const b of [...document.querySelectorAll('#vues [data-vue]')]) {
            b.click();
            await new Promise((r) => requestAnimationFrame(r));
            for (const th of document.querySelectorAll('.view.on .vtab th')) {
              if (!/[Ͱ-Ͽ]/.test(th.textContent)) continue;
              out.vus++;
              const lu = th.innerText;
              if (/[ΗΣΤΓ]/.test(lu) && !/[ΗΣΤΓ]/.test(th.textContent)) out.fautes.push(`${th.textContent} → ${lu}`);
            }
          }
          document.querySelector('#vues [data-vue]').click();
          return out;
        });
        if (cle === 'soudures') verif('en-têtes en capitales : η reste η, σ reste σ (jamais « H », « Σ »)', grec.vus > 0 && !grec.fautes.length, JSON.stringify(grec));
        // l'état VERROUILLÉ des briques (C.segments, C.texte, C.case avec desactive=True) se VOIT : les fragments rendus
        // par les briques elles-mêmes (Python), posés dans le cadre Données à côté des mêmes briques actives, et comparés
        // à l'œil (couleurs calculées) — un segment désactivé ressemblait trait pour trait à un segment actif
        const BRIQUES = [
          'import json, sys',
          'sys.path.insert(0, sys.argv[1])',
          'from api_web import commun as C',
          'o = [("a", "Rive"), ("b", "Continue"), ("c", "Encastrée")]',
          'print(json.dumps({k: C.segments(["essai", "s"], "a", o, desactive=v) + C.texte(["essai", "t"], "D1", desactive=v)',
          '                  + C.case(["essai", "c"], True, "Appui libre", desactive=v) for k, v in (("actif", False), ("verrou", True))}))',
        ].join('\n');
        const fr = require('child_process').spawnSync(process.env.PYTHON || 'python3', ['-c', BRIQUES, path.join(__dirname, '..', '..')], { encoding: 'utf8' });
        let briques = null;
        try { briques = JSON.parse(fr.stdout); } catch (e) { /* le contrôle rougit */ }
        const verrou = briques && await g.evaluate((b) => {
          const z = document.querySelector('#donnees');
          z.insertAdjacentHTML('afterbegin', `<div class="rows" id="essai-actif">${b.actif}</div><div class="rows" id="essai-verrou">${b.verrou}</div>`);
          const cs = (s) => getComputedStyle(document.querySelector(s));
          const diff = (s, p) => cs(`#essai-actif ${s}`)[p] !== cs(`#essai-verrou ${s}`)[p];
          const out = {
            segment: diff('.seg button:not(.on)', 'color'), retenu: diff('.seg button.on', 'backgroundColor') || diff('.seg button.on', 'color'),
            bande: diff('.seg', 'backgroundColor'), curseur: cs('#essai-verrou .seg button').cursor, texte: diff('.field', 'backgroundColor'),
            case: diff('.case', 'color'), lisible: cs('#essai-verrou .seg button.on').color !== cs('#essai-verrou .seg').backgroundColor,
          };
          document.getElementById('essai-actif').remove(); document.getElementById('essai-verrou').remove();
          return out;
        }, briques);
        verif('l\'état verrouillé des briques se voit (segments, texte, case), le choix retenu reste lisible',
          verrou && verrou.segment && verrou.retenu && verrou.bande && verrou.curseur === 'not-allowed' && verrou.texte && verrou.case && verrou.lisible,
          JSON.stringify(verrou || String(fr.stderr).slice(0, 200)));
        // télécharger un fichier propre au module : le moteur rend { fichier: { nom, type, texte } } ; ici la réponse
        // est simulée (le routeur de l'autre équipe la rendra) — le nom arrive piégé et repart nettoyé
        await g.evaluate(() => {
          document.querySelector('#donnees').insertAdjacentHTML('afterbegin', '<button type="button" class="btn sm" data-telecharger="essai">Télécharger</button>');
          window.__vu = null;
          window.__simuler = (q) => {
            if (q.action !== 'telecharger') return null;
            window.__vu = q;
            return q.quoi === 'essai' ? { ok: true, fichier: { nom: '../../dossier/essai..json', type: 'application/json', texte: '{"écran": "Streamlit", "a": 1}' } }
              : { ok: false, erreur: 'pas de fichier pour cette note' };
          };
        });
        const [dl] = await Promise.all([g.waitForEvent('download', { timeout: 20000 }), g.click('#donnees [data-telecharger="essai"]')]);
        const contenu = require('fs').readFileSync(await dl.path(), 'utf8');
        const vu = await g.evaluate(() => window.__vu);
        await verifProxy(g, 'télécharger : la requête part au moteur (action, quoi, état) et le fichier arrive sous un nom nettoyé',
          vu && vu.action === 'telecharger' && vu.quoi === 'essai' && vu.etat && dl.suggestedFilename() === 'essai.json' && contenu === '{"écran": "Streamlit", "a": 1}',
          JSON.stringify({ nom: dl.suggestedFilename(), contenu, action: vu && vu.action, quoi: vu && vu.quoi }));
        await g.evaluate(() => { document.querySelector('[data-telecharger="essai"]').dataset.telecharger = 'refuse'; });
        await g.click('#donnees [data-telecharger="refuse"]');
        await g.waitForTimeout(400);
        const tst = await g.evaluate(() => { const t = document.getElementById('toast'); return { vu: t.checkVisibility(), texte: t.textContent, erreur: t.classList.contains('erreur') }; });
        await verifProxy(g, 'télécharger : un refus du moteur s\'affiche en message', tst.vu && tst.erreur && /refusé.*pas de fichier pour cette note/.test(tst.texte), JSON.stringify(tst));
        // un module qui ne rend aucune vue : un texte neutre (ni « impossible », ni erreur)
        await g.evaluate(() => {
          window.__simuler = null;
          window.__retoucher = (json) => { const r = JSON.parse(json); if (r.ok && r.vues) r.vues = []; return JSON.stringify(r); };
        });
        // « ajouter » recalcule toujours (contrat commun) : sa réponse arrive sans vue
        await ajouterElement(g);
        await g.waitForFunction(() => !document.querySelector('.calcule.on'), null, { timeout: 60000 });
        await g.waitForTimeout(300);
        const sv = await g.evaluate(() => ({ texte: document.getElementById('stage').textContent.trim(), zoom: document.getElementById('zoom').checkVisibility() }));
        await verifProxy(g, 'aucune vue : un texte neutre, sans barre de zoom', sv.texte === 'Pas de dessin pour cette note.' && !sv.zoom, JSON.stringify(sv));
        await g.evaluate(() => { window.__retoucher = null; });
        // une réponse illisible du moteur (un « Infinity », que JSON ne connaît pas) : un message, et l'établi reste
        // vivant — la requête restait sans réponse, la file du moteur bloquée, « Calcul… » sans fin
        const nAvant = await nElements(g);
        await g.evaluate(() => { window.__retoucher = (json) => { window.__retoucher = null; return json.replace(/"ok": true/, '"ok": true, "x": Infinity'); }; });
        await ajouterElement(g);
        const libre = await g.waitForFunction(() => !document.querySelector('.calcule.on'), null, { timeout: 10000 }).then(() => true, () => false);
        const ill = await g.evaluate(() => { const t = document.getElementById('toast'); return { vu: t.checkVisibility(), texte: t.textContent, erreur: t.classList.contains('erreur') }; });
        await ajouterElement(g);
        const repart = await g.waitForFunction(() => !document.querySelector('.calcule.on'), null, { timeout: 30000 }).then(() => true, () => false);
        const nApres = await nElements(g);
        await verifProxy(g, 'une réponse illisible du moteur : un message, et le calcul suivant passe (la file du moteur ne se bloque pas)',
          libre && ill.vu && ill.erreur && /réponse illisible du moteur/.test(ill.texte) && repart && nApres === nAvant + 1, JSON.stringify({ libre, ...ill, repart, nAvant, nApres }));
        // les erreurs de la réponse illisible sont attendues : la console les dit, la page n'a pas levé
        g.erreurs = g.erreurs.filter((x) => !/réponse illisible du moteur/.test(x));
        verif('gestes communs : aucune erreur JavaScript', !g.erreurs.length, g.erreurs.join(' | ').slice(0, 300));
      }
      await g.context().close();
      // le taux d'une note au-delà de 999 % : l'en-tête du téléphone et la carte de l'accueil écrivent « > 999 % » (la
      // valeur exacte au survol), comme les pastilles du moteur ; un taux de huit chiffres en sortait
      const tt = await contexte(390, 844, true);
      if (await neuve(tt, cle, 'taux énorme')) {
        await tt.evaluate(() => { window.__retoucher = (json) => { const r = JSON.parse(json); if (r.ok && r.resume) r.resume.taux = 12345678; return JSON.stringify(r); }; });
        await ajouterElement(tt);
        await tt.waitForFunction(() => !document.querySelector('.calcule.on'), null, { timeout: 60000 });
        await tt.evaluate(() => { window.__retoucher = null; });
        const vuesTaux = await interceptees(tt);   // (lu dans l'établi, où la retouche a joué : l'accueil, plus bas, est un autre document)
        const ch = await tt.evaluate(() => {
          const c = document.getElementById('chip-m'), r = c.getBoundingClientRect(), m = document.getElementById('menu-m').getBoundingClientRect();
          return { texte: c.textContent, titre: c.title, vu: c.checkVisibility(), l: Math.round(r.width), entier: c.scrollWidth <= c.clientWidth + 1 && r.right <= m.left + 0.5,
            nom: Math.round(document.getElementById('nom-note-m').getBoundingClientRect().width) };
        });
        await verifProxy(tt, 'taux de plus de 999 % · téléphone : l\'en-tête écrit « > 999 % » (la valeur exacte au survol), la pastille entière, le nom lisible',
          ch.vu && ch.texte === '>\u00a0999\u00a0%' && ch.titre === '12\u202f345\u202f678\u00a0%' && ch.entier && ch.l <= 90 && ch.nom >= 150, JSON.stringify(ch));
        await tt.goto(`${BASE}/index.html`);
        await tt.waitForTimeout(300);
        const ca = await tt.evaluate(() => {
          const c = document.querySelector('#recentes .rcard .chip');
          if (!c) return null;
          const r = c.getBoundingClientRect(), m = c.closest('.m').getBoundingClientRect();
          return { texte: c.textContent, titre: c.title, vu: c.checkVisibility(), dedans: r.right <= m.right + 0.5 && c.scrollWidth <= c.clientWidth + 1 };
        });
        await verifProxy(tt, 'taux de plus de 999 % · accueil : la carte de la note écrit « > 999 % », la valeur exacte au survol, la pastille dans sa carte',
          ca && ca.vu && ca.texte === '>\u00a0999\u00a0%' && ca.titre === '12\u202f345\u202f678\u00a0%' && ca.dedans, JSON.stringify(ca), vuesTaux);
        verif('taux de plus de 999 % : aucune erreur JavaScript', !tt.erreurs.length, tt.erreurs.join(' | ').slice(0, 300));
      }
      await tt.context().close();
    }

    // ------------------------------------------------ numpy : chargé pour ceux qui s'en servent, à la demande sinon
    if (PARTIES.includes('numpy')) {
      const man = await (await p.request.get(`${BASE}/moteur/manifeste.json`)).json();
      const sans = Object.keys(MODS).find((k) => !(man.avec_numpy || []).includes(k));
      const avec = (man.avec_numpy || []).find((k) => MODS[k]);
      if (sans) {
        const g = await contexte(1280, 800, false);
        await g.goto(`${BASE}/${MODS[sans].page}`);
        await pretEcran(g);
        const ok = !(await echecEcran(g));
        verif(`numpy : ${sans} démarre sans le charger`, ok && !g.requetes.some((u) => /numpy-.*\.whl/.test(u)), g.requetes.filter((u) => /numpy/.test(u)).join(', '));
        await g.context().close();
      }
      if (avec) {
        // le manifeste « oublie » ce module : numpy doit être chargé à la demande (le guet du travailleur) et la note
        // calculée quand même
        const g = await contexte(1280, 800, false);
        await g.context().route('**/moteur/manifeste.json', async (route) => {
          const r = await route.fetch();
          const j = await r.json();
          j.avec_numpy = [];
          await route.fulfill({ response: r, json: j });
        });
        await g.goto(`${BASE}/${MODS[avec].page}`);
        await pretEcran(g);
        const etat = { ok: !(await echecEcran(g)), resultat: await g.evaluate(() => !!document.querySelector('#resultat .verdict, #resultat .el')) };
        verif(`numpy : ${avec} oublié du manifeste se calcule quand même (numpy chargé à la demande)`,
          etat.ok && etat.resultat && g.requetes.some((u) => /numpy-.*\.whl/.test(u)), JSON.stringify({ ...etat, numpy: g.requetes.filter((u) => /numpy/.test(u)) }));
        await g.context().close();
      }
    }
  }

  // ---------------------------------------------------------------- télécharger, de bout en bout
  // Le protocole entier, sans rien simuler : un bouton RENDU PAR UN MODULE (C.bouton_telecharger, en Python) → le clic
  // → le travailleur → le routeur (action « telecharger », contrôle du fichier par refus_fichier) → le Blob → le fichier
  // que Chromium enregistre, sous la politique de sécurité du site. Aucun module publié ne propose encore de fichier :
  // le navigateur reçoit ici un paquet du moteur où le module des poutres en propose (le code AJOUT, ajouté à
  // api_web/poutre.py à la volée ; le manifeste suit l'empreinte du paquet). Rien de ceci n'est publié.
  //   filtre « telecharger »
  if (!FILTRE || FILTRE === 'telecharger') {
    const fs = require('fs');
    const AJOUT = [
      '# --- ajouté à la volée par site/web/verifier_site.js (télécharger, de bout en bout) : jamais publié',
      'import json as _json_essai',
      '_resultat_publie = resultat',
      '',
      '',
      'def resultat(etat):',
      '    r = _resultat_publie(etat)',
      '    b = "".join(C.bouton_telecharger(q, t) for q, t in (("json", "JSON de la note"), ("nom-piege", "Nom piégé"),',
      '                                                         ("type-html", "Page HTML"), ("inconnu", "Inconnu")))',
      '    r["donnees"] = \'<div class="essai-telecharger">\' + b + "</div>" + r["donnees"]',
      '    r["volets"] = r["volets"].replace(\'<div class="ck-sub">\', C.bouton_telecharger("json", "JSON de la note") + \'<div class="ck-sub">\')',
      '    return r',
      '',
      '',
      'def telecharger(etat, quoi):',
      '    if quoi == "json":',
      '        return {"nom": C.nom_fichier("Poutre P1/2 : RDC « essai »", "json"), "type": "application/json",',
      '                "texte": _json_essai.dumps(etat, ensure_ascii=False)}',
      '    if quoi == "nom-piege":',
      '        return {"nom": "../../poutre.json", "type": "application/json", "texte": "{}"}',
      '    if quoi == "type-html":',
      '        return {"nom": "page.html", "type": "text/html", "texte": "<script>window.__piege = 1</script>"}',
      '    return None',
    ].join('\n');
    // le paquet d'essai : celui du site, où api_web/poutre.py reçoit AJOUT (Python le réécrit ; le texte passe en base64)
    const ZIPPER = [
      'import base64, io, sys, zipfile',
      'ajout = base64.b64decode(sys.argv[1])',
      'src = zipfile.ZipFile(io.BytesIO(sys.stdin.buffer.read()))',
      'out = io.BytesIO()',
      'with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:',
      '    for i in src.infolist():',
      '        d = src.read(i)',
      '        z.writestr(i, d + b"\\n\\n" + ajout + b"\\n" if i.filename == "api_web/poutre.py" else d)',
      'sys.stdout.buffer.write(out.getvalue())',
    ].join('\n');
    const zip0 = await (await p.request.get(`${BASE}/moteur/moteur.zip`)).body();
    const fait = require('child_process').spawnSync(process.env.PYTHON || 'python3', ['-I', '-c', ZIPPER, Buffer.from(AJOUT).toString('base64')],
      { input: zip0, maxBuffer: 1 << 27 });
    const zipEssai = fait.stdout;
    const shaEssai = require('crypto').createHash('sha256').update(zipEssai || '').digest('hex');
    verif('télécharger : le paquet d\'essai se prépare (le module des poutres y propose des fichiers)', fait.status === 0 && zipEssai.length > zip0.length / 2,
      String(fait.stderr || fait.error || '').slice(0, 300));
    const MODS = await p.evaluate(async () => (await import('./js/modules.js')).MODULES);
    const prepare = async (w, h, tel) => {
      const c = await b.newContext({ viewport: { width: w, height: h }, deviceScaleFactor: 2, isMobile: tel, hasTouch: tel, acceptDownloads: true });
      await c.route('**/moteur/manifeste.json', async (route) => {
        const r = await route.fetch();
        const j = await r.json();
        j.sha256 = shaEssai;
        await route.fulfill({ response: r, json: j });
      });
      await c.route('**/moteur/moteur.zip*', (route) => route.fulfill({ status: 200, contentType: 'application/zip', body: zipEssai }));
      // toute violation de la politique de sécurité est notée (un fichier qui s'exécuterait, une ressource refusée…)
      await c.addInitScript(() => {
        window.__csp = [];
        document.addEventListener('securitypolicyviolation', (e) => window.__csp.push(`${e.violatedDirective} ${e.blockedURI}`));
      });
      const pg = await c.newPage();
      pg.erreurs = [];
      pg.on('pageerror', (e) => pg.erreurs.push(e.message));
      pg.on('console', (m) => { if (m.type() === 'error') pg.erreurs.push(m.text().slice(0, 300)); });
      return pg;
    };
    const ouvrir = async (pg, cle) => {
      const rep = await pg.goto(`${BASE}/${MODS[cle].page}?chantier=${encodeURIComponent('Contrôle')}&nom=${encodeURIComponent('Essai télécharger')}`);
      await pretEcran(pg);
      return rep;
    };
    const visible = (pg, s) => pg.evaluate((s) => [...document.querySelectorAll(s)].some((e) => e.checkVisibility({ visibilityProperty: true, opacityProperty: true })
      && e.getBoundingClientRect().width > 20 && e.getBoundingClientRect().height > 20), s);
    const message = (pg) => pg.evaluate(() => { const t = document.getElementById('toast'); return { vu: t.checkVisibility(), texte: t.textContent, erreur: t.classList.contains('erreur') }; });
    const etatNote = (pg) => pg.evaluate(() => {
      const id = new URLSearchParams(location.search).get('note');
      return { id, etat: JSON.parse(localStorage.getItem('stab.notes.v1'))[id].etat };
    });
    // un clic qui ne doit RIEN faire télécharger : le refus du routeur arrive en message
    const refuse = async (pg, sel, motif, nom) => {
      const att = pg.waitForEvent('download', { timeout: 3000 }).then((d) => d.suggestedFilename(), () => null);
      await pg.click(sel);
      const fichier = await att;
      const t = await message(pg);
      verif(`télécharger · ${nom} : refusé, aucun fichier enregistré, un message en français`, fichier === null && t.vu && t.erreur && motif.test(t.texte),
        JSON.stringify({ fichier, ...t }));
    };
    const NOM = 'Poutre P1-2 - RDC « essai ».json';

    // ------------------------------------------------ au PC
    const g = await prepare(1440, 900, false);
    const rep = await ouvrir(g, 'poutre');
    verif('télécharger · PC : le bouton rendu par le module (C.bouton_telecharger) est posé et visible', await visible(g, '#donnees [data-telecharger="json"]'));
    const [dl] = await Promise.all([g.waitForEvent('download', { timeout: 30000 }), g.click('#donnees [data-telecharger="json"]')]);
    const contenu = fs.readFileSync(await dl.path(), 'utf8');
    const note = await etatNote(g);
    let relu = null;
    try { relu = JSON.parse(contenu); } catch (e) { /* illisible : le contrôle rougit */ }
    verif('télécharger · PC : le clic → le routeur → le fichier enregistré sous le nom donné par le module, avec l\'état de la note',
      dl.suggestedFilename() === NOM && relu !== null && JSON.stringify(relu) === JSON.stringify(note.etat),
      JSON.stringify({ nom: dl.suggestedFilename(), contenu: contenu.slice(0, 80) }));
    const t0 = await message(g);
    verif('télécharger · PC : un message dit le fichier téléchargé', t0.vu && !t0.erreur && t0.texte === `${NOM} téléchargé`, JSON.stringify(t0));
    await refuse(g, '#donnees [data-telecharger="nom-piege"]', /^Téléchargement refusé : Le fichier « nom-piege » est refusé : le nom du fichier ne peut contenir/, 'un nom de fichier qui remonte les dossiers');
    await refuse(g, '#donnees [data-telecharger="type-html"]', /^Téléchargement refusé : .*type de fichier non permis : « text\/html »/, 'une page HTML');
    await refuse(g, '#donnees [data-telecharger="inconnu"]', /^Téléchargement refusé : Fichier inconnu : « inconnu »/, 'un fichier que le module ne connaît pas');
    // depuis la fenêtre de calcul : le fichier arrive, la fenêtre reste ouverte
    await g.click('#resultat [data-calcul]');
    await g.waitForTimeout(250);
    const [dl2] = await Promise.all([g.waitForEvent('download', { timeout: 30000 }), g.click('.flyout.on.calcul [data-telecharger="json"]')]);
    await g.waitForTimeout(300);
    verif('télécharger · PC : depuis la fenêtre de calcul, le fichier arrive et la fenêtre reste ouverte',
      dl2.suggestedFilename() === NOM && await visible(g, '.flyout.on.calcul'), dl2.suggestedFilename());
    await g.keyboard.press('Escape');
    // la note elle-même (.stab) passe par le même chemin d'enregistrement
    const [dl3] = await Promise.all([g.waitForEvent('download', { timeout: 30000 }), g.click('.top [data-action="exporter"]')]);
    let stab = null;
    try { stab = JSON.parse(fs.readFileSync(await dl3.path(), 'utf8')); } catch (e) { /* illisible : le contrôle rougit */ }
    verif('exporter la note : le fichier « chantier - nom.stab » arrive, la note entière',
      dl3.suggestedFilename() === 'Contrôle - Essai télécharger.stab' && stab && stab.format === 'stab' && stab.note.id === note.id, dl3.suggestedFilename());
    const csp = rep.headers()['content-security-policy'] || '';
    const apres = await g.evaluate(() => ({ csp: window.__csp, piege: window.__piege }));
    verif('télécharger · PC : sous la politique de sécurité du site, aucune violation, rien du fichier exécuté, aucune erreur JavaScript',
      /script-src 'self'/.test(csp) && !apres.csp.length && apres.piege === undefined && !g.erreurs.length,
      JSON.stringify({ csp: csp.slice(0, 40), violations: apres.csp, erreurs: g.erreurs.slice(0, 3) }));
    // un module publié sans fichier à proposer : le VRAI routeur refuse, en français (le flambement : la dalle fait
    // désormais sa note PDF, et le taux d'armature son bordereau CSV — Lot Q, 10/11/2026 —, ils ont un « telecharger »)
    await ouvrir(g, 'flambement');
    await g.evaluate(() => document.querySelector('#donnees').insertAdjacentHTML('afterbegin', '<button type="button" class="btn sm" data-telecharger="json">JSON</button>'));
    await refuse(g, '#donnees [data-telecharger="json"]', /^Téléchargement refusé : Ce module ne propose aucun fichier à télécharger\.$/, 'un module sans fichier (flambement)');
    await g.context().close();

    // ------------------------------------------------ au téléphone (le même bouton, dans l'onglet Données)
    const tl = await prepare(390, 844, true);
    await ouvrir(tl, 'poutre');
    verif('télécharger · téléphone : le bouton du module est posé et visible', await visible(tl, '#donnees [data-telecharger="json"]'));
    const [dl4] = await Promise.all([tl.waitForEvent('download', { timeout: 30000 }), tl.click('#donnees [data-telecharger="json"]')]);
    let relu4 = null;
    try { relu4 = JSON.parse(fs.readFileSync(await dl4.path(), 'utf8')); } catch (e) { /* illisible : le contrôle rougit */ }
    verif('télécharger · téléphone : le fichier arrive sous le même nom, avec l\'état de la note',
      dl4.suggestedFilename() === NOM && relu4 && JSON.stringify(relu4) === JSON.stringify((await etatNote(tl)).etat), dl4.suggestedFilename());
    verif('télécharger · téléphone : aucune violation de la politique de sécurité, aucune erreur JavaScript',
      !(await tl.evaluate(() => window.__csp.length)) && !tl.erreurs.length, tl.erreurs.join(' | ').slice(0, 300));
    await tl.context().close();
  }

  // ---------------------------------------------------------------- le menu « Exporter » (fondations de grues, 12/11/2026)
  // UN bouton en bas des résultats, son menu (etabli_compact.exporter ; js/compact.js l'ouvre, vers le haut quand la place
  // manque) : au PC, en tablette portrait et au téléphone. Ce que l'œil voit : le menu ouvert VU, entier dans l'écran,
  // chaque ligne atteinte (le point touché en son centre est bien elle), assez haute pour le doigt, aucun texte coupé ;
  // « DWG pour AutoCAD » télécharge le fichier « rbar.ouvrage » de la note (son cartouche dit la note et son chantier) et
  // referme le menu ; « Contrôle avant export » ouvre sa fenêtre (ce qui part, d'où, prêt à partir).
  //   filtre « exporter »
  if (!FILTRE || FILTRE === 'exporter') {
    const fs = require('fs');
    const LIGNES = ['Contrôle avant export', 'Plans PDF', 'DWG pour AutoCAD', 'Plan de principe (.dxf)',
      'Armatures (.csv)', 'Cas de la grue (.csv)', 'Modèles de poutre pour RBAR (.json)'];
    const DUREES = {};
    const B = '#resultat .et-exp [data-menu]';
    for (const [fmt, w, h, tel, nom] of [['PC', 1440, 900, false, 'pc'], ['tablette portrait', 820, 1180, false, 'tab_portrait'], ['téléphone', 390, 844, true, 'tel']]) {
      const c = await b.newContext({ viewport: { width: w, height: h }, deviceScaleFactor: 2, isMobile: tel, hasTouch: tel, acceptDownloads: true });
      const g = await c.newPage();
      const erreursPage = [];
      g.on('pageerror', (e) => erreursPage.push(e.message));
      g.on('console', (m) => { if (m.type() === 'error') erreursPage.push(m.text().slice(0, 300)); });
      const toucher = (s) => (tel ? g.tap(s) : g.click(s));
      // (l'adresse SANS « .html » : le serveur local jette la requête d'une adresse en « .html », plus sévère que Cloudflare)
      await g.goto(`${BASE}/fondations-grues?chantier=${encodeURIComponent('Greenwood')}&nom=${encodeURIComponent('Fondation grue tour GT1')}`);
      await pretEcran(g);
      if (tel) { await g.click('.mtabs [data-onglet="resultat"]'); await g.waitForTimeout(250); }
      await g.locator(B).scrollIntoViewIfNeeded();
      const bouton = await g.evaluate((s) => {
        const e = document.querySelectorAll(s);
        if (e.length !== 1) return { n: e.length };
        const r = e[0].getBoundingClientRect();
        return { n: 1, vu: e[0].checkVisibility({ visibilityProperty: true, opacityProperty: true }), w: Math.round(r.width), h: Math.round(r.height),
          texte: e[0].textContent.trim(), dedans: r.left >= -0.5 && r.right <= innerWidth + 0.5 };
      }, B);
      verif(`exporter · ${fmt} : UN bouton « Exporter » dans les résultats, vu, entier, assez grand pour le doigt`,
        bouton.n === 1 && bouton.vu && bouton.dedans && bouton.texte === 'Exporter' && bouton.h >= (tel ? 40 : 28) && bouton.w >= 80, JSON.stringify(bouton));
      await toucher(B);
      await g.waitForTimeout(250);
      // (« atteinte » : le point touché est bien la ligne, à son bord gauche — l'icône —, en son centre et à son bord droit ;
      //  le 12/11/2026, au PC, le centre l'était, mais la colonne coupait le bord gauche : les icônes ne se voyaient plus)
      const menu = await g.evaluate(() => {
        const m = document.querySelector('#resultat .et-exp'), l = m.querySelector('.et-mn-l'), q = l.getBoundingClientRect(), entrees = [...l.querySelectorAll('button')];
        const col = document.getElementById('resultat').getBoundingClientRect();
        const atteinte = (e) => { e.scrollIntoView({ block: 'nearest' }); const r = e.getBoundingClientRect(), y = (r.top + r.bottom) / 2;
          return [r.left + 6, (r.left + r.right) / 2, r.right - 6].every((x) => { const t = document.elementFromPoint(x, y); return !!t && e.contains(t); }); };
        return { vu: l.checkVisibility({ visibilityProperty: true, opacityProperty: true }), ouvert: m.querySelector('[data-menu]').getAttribute('aria-expanded') === 'true',
          dedans: q.left >= -0.5 && q.top >= -0.5 && q.right <= innerWidth + 0.5 && q.bottom <= innerHeight + 0.5
            && q.left >= col.left - 0.5 && q.right <= col.right + 0.5 && q.top >= col.top - 0.5 && q.bottom <= col.bottom + 0.5,
          touche: entrees.length > 0 && entrees.every(atteinte), defile: l.scrollHeight > l.clientHeight + 1,
          titres: entrees.map((e) => (e.querySelector('b') || e).textContent), eteintes: entrees.filter((e) => e.disabled).map((e) => (e.querySelector('b') || e).textContent),
          hMin: Math.round(Math.min(...entrees.map((x) => x.getBoundingClientRect().height))),
          coupes: entrees.filter((e) => [...e.querySelectorAll('b, small')].some((t) => t.scrollWidth > t.clientWidth + 1)).map((e) => (e.querySelector('b') || e).textContent),
          boite: [q.left, q.top, q.right, q.bottom].map(Math.round).join(','), haut: l.classList.contains('haut') };
      });
      verif(`exporter · ${fmt} : le menu s'ouvre, VU et entier dans l'écran ET dans la colonne des résultats, chaque ligne atteinte d'un bord à l'autre (rien ne la couvre), haute d'au moins 40 px, `
        + 'aucun texte coupé ; ses sept lignes dans l\'ordre, aucune éteinte (la note neuve est prête à partir)',
      menu.vu && menu.ouvert && menu.dedans && menu.touche && menu.hMin >= 40 && !menu.coupes.length && JSON.stringify(menu.titres) === JSON.stringify(LIGNES)
        && !menu.eteintes.length, JSON.stringify(menu));
      await g.screenshot({ path: path.join(OUT, `site_exporter_${nom}.png`) });
      const [dl] = await Promise.all([g.waitForEvent('download', { timeout: 60000 }), toucher('#resultat .et-exp-l [data-telecharger="ouvrage"]')]);
      let o = null;
      try { o = JSON.parse(fs.readFileSync(await dl.path(), 'utf8')); } catch (e) { /* illisible : le contrôle rougit */ }
      await g.waitForTimeout(200);
      const ferme = await g.evaluate(() => document.querySelector('#resultat .et-exp .et-mn-l').hidden);
      verif(`exporter · ${fmt} : « DWG pour AutoCAD » télécharge le fichier « rbar.ouvrage » de la note (cartouche : la note, son chantier, la date), et le menu se referme`,
        dl.suggestedFilename() === 'F1 - ouvrage RBAR.json' && !!o && o.format === 'rbar.ouvrage' && o.version === 1 && !!o.cartouche
          && o.cartouche.projet === 'Greenwood' && o.cartouche.titre === 'Fondation grue tour GT1' && /^\d{4}-\d{2}-\d{2}$/.test(o.cartouche.date || '') && ferme,
        JSON.stringify({ nom: dl.suggestedFilename(), cartouche: o && o.cartouche, ferme }));
      // les PLANS PDF : le moteur de RBAR (WebAssembly, js/plans.js) les fait dans le navigateur, du même fichier — UN PDF, une
      // page par feuille (RBAR 0.4.40) ; le menu ouvert a préchauffé le moteur ; un second clic sort du même calcul.
      // Chronométrés du clic au fichier reçu ; les pages du PDF comptées (ses objets « /Type /Page »).
      // PENDANT l'attente, ce que l'œil voit est relevé tous les quarts de seconde : le message reste (il dit l'étape et les
      // secondes) jusqu'au fichier — le 12/11/2026, il s'effaçait après 2,6 s, et le propriétaire a attendu 30 s sur sa
      // tablette sans savoir si le plan venait.
      const plan = async (cle) => {
        await toucher(B);
        await g.waitForTimeout(150);
        const t0 = Date.now();
        let recu = null;
        const attente = g.waitForEvent('download', { timeout: 180000 }).then((d) => { recu = d; return d; });
        await toucher(`#resultat .et-exp-l [data-plans="${cle}"]`);
        const vus = [];
        while (!recu && Date.now() - t0 < 180000) {
          const v = await g.evaluate(() => { const t = document.getElementById('toast');
            return { vu: t.checkVisibility({ visibilityProperty: true, opacityProperty: true }), texte: t.textContent }; });
          vus.push({ ms: Date.now() - t0, ...v });
          await g.waitForTimeout(250);
        }
        const d = await attente;
        const ms = Date.now() - t0;
        const o = fs.readFileSync(await d.path());
        await g.waitForTimeout(200);
        const toast = await g.evaluate(() => { const t = document.getElementById('toast'); return { vu: t.checkVisibility(), texte: t.textContent, erreur: t.classList.contains('erreur') }; });
        // (l'attente proprement dite : les relevés d'avant la dernière demi-seconde, où le message final peut déjà s'écrire)
        const pendant = vus.filter((v) => v.ms < ms - 500);
        const ATTENTE = /^Plans en cours — (écriture du fichier de l'ouvrage|chargement du moteur de RBAR( \(\d+(,\d)? Mo reçus\))?|dessin des feuilles par RBAR)…$/;
        return { nom: d.suggestedFilename(), entete: o.subarray(0, 8).toString('latin1'), octets: o.length, ms, toast,
          pages: (o.toString('latin1').match(/\/Type\s*\/Page(?![A-Za-z])/g) || []).length,
          attente: { releves: pendant.length, muets: pendant.filter((v) => !v.vu || !ATTENTE.test(v.texte)).map((v) => `${v.ms} ms : ${v.vu ? v.texte : '(rien à l\'écran)'}`),
            etapes: [...new Set(pendant.map((v) => v.texte.replace(/^Plans en cours — /, '').replace(/ \(.*$|…$/g, '')))],
            mo: pendant.some((v) => / \(\d+(,\d)? Mo reçus\)…$/.test(v.texte)), dernier: pendant.length ? pendant[pendant.length - 1].ms : 0 } };
      };
      const coffrage = await plan('tous');
      const encore = await plan('tous');
      DUREES[fmt] = { premier: coffrage.ms, encore: encore.ms, etapes: coffrage.attente.etapes, mo: coffrage.attente.mo };
      // (les FEUILLES : le message les compte par plan, d'après le compte rendu de RBAR ; le PDF doit en avoir autant de pages.
      //  Le 12/11/2026, une ligne par plan n'enregistrait que la première feuille de chacun : 2 sur 5, et rien ne le disait.
      //  La note neuve fait DEUX feuilles, une par plan, depuis RBAR 0.4.41 : ses pieux, posés sur les faces de la poutre
      //  transversale, en faisaient cinq — un « Détail 1 » sur toute la poutre, des pieux de l'autre semelle — 13/11/2026)
      // (le nom porte l'heure de l'export : un plan dépassé ne garde plus le nom du nouveau — 13/11/2026)
      const NOM = /^F1 - plans - \d{4}-\d{2}-\d{2} \d{2}h\d{2}\.pdf$/;
      // (et ce que RBAR change à la note sans le noter, dit à l'écran : depuis 0.4.43, la cage de la poutre support passe entre
      //  les lits des semelles au croisement — son enrobage est RELEVÉ ; la note neuve, poutres de même hauteur : 61 et 65 mm
      //  au lieu de 40. Ces mots sont ceux de RBAR : s'ils changent, ce contrôle rougit — js/etabli.js les cherche)
      const FINAL = /^F1 - plans - \d{4}-\d{2}-\d{2} \d{2}h\d{2}\.pdf téléchargé : (\d+) feuilles \(coffrage (\d+), armatures (\d+)\) en \d+,\d s( — (moteur prêt en \d+,\d s, )?dessin \d+,\d s)?( — RBAR : (.+))?$/;
      const [, n1, c1, a1, dessin1, , , rbar1] = FINAL.exec(coffrage.toast.texte) || [];
      const [, n2, , , dessin2, , , rbar2] = FINAL.exec(encore.toast.texte) || [];
      const RELEVE = /cage emboîtée .* enrobage du dessus 61 mm et du dessous 65 mm \(40 mm dans le modèle\)/;
      verif(`exporter · ${fmt} : « Plans PDF » : le moteur de RBAR fait les plans DANS le navigateur — UN vrai PDF au nom de la fondation, `
        + 'une page par feuille, TOUTES les feuilles (autant de pages que le compte rendu de RBAR en compte, dites à l\'écran) — deux pour la note neuve, '
        + 'une de coffrage, une d\'armatures (RBAR 0.4.41) ; l\'enrobage relevé par RBAR au croisement (0.4.43) dit à l\'écran, '
        + 'la durée dite (et celle du dessin) ; un second clic ne refait pas le calcul',
      NOM.test(coffrage.nom) && NOM.test(encore.nom) && coffrage.entete.startsWith('%PDF-1.') && coffrage.octets > 40000
        && !!n1 && Number(n1) === coffrage.pages && Number(n1) === 2 && Number(c1) === 1 && Number(a1) === 1 && !!dessin1
        && n2 === n1 && !dessin2 && encore.octets === coffrage.octets && encore.pages === coffrage.pages
        && RELEVE.test(rbar1 || '') && RELEVE.test(rbar2 || '')
        && !coffrage.toast.erreur && !encore.toast.erreur && encore.ms < coffrage.ms,
      JSON.stringify({ premier: { ...coffrage, attente: undefined }, encore: { ...encore, attente: undefined } }));
      verif(`exporter · ${fmt} : PENDANT le premier plan, le message reste à l'écran jusqu'au fichier et dit l'étape (le dessin `
        + 'des feuilles, au moins) — le 12/11/2026, il s\'effaçait après 2,6 s : 30 s d\'écran muet sur la tablette du propriétaire',
      coffrage.attente.releves >= 4 && !coffrage.attente.muets.length && coffrage.attente.etapes.includes('dessin des feuilles par RBAR')
        && (coffrage.ms < 3500 || coffrage.attente.dernier > 3000),
      JSON.stringify(coffrage.attente));
      await toucher(B);
      await g.waitForTimeout(200);
      await toucher('#resultat .et-exp-l [data-calcul="export"]');
      await g.waitForTimeout(400);
      const fen = await g.evaluate(() => { const f = document.querySelector('.flyout.on.calcul'); return f ? { vu: f.checkVisibility(), texte: f.textContent.replace(/\s+/g, ' ') } : null; });
      verif(`exporter · ${fmt} : « Contrôle avant export » ouvre sa fenêtre — ce qui part et d'où (les cellules du classeur), prêt à partir`,
        !!fen && fen.vu && /G129:G132/.test(fen.texte) && /prêt à partir/.test(fen.texte), fen && fen.texte.slice(0, 200));
      await g.screenshot({ path: path.join(OUT, `site_exporter_controle_${nom}.png`) });
      verif(`exporter · ${fmt} : aucune erreur JavaScript`, !erreursPage.length, erreursPage.join(' | ').slice(0, 300));
      await c.close();
    }
    // TABLETTE PAYSAGE, le format du propriétaire (Chrome sur une tablette Samsung : ≈ 1 280 × 654 de page, tactile) : une
    // valeur changée, puis « Exporter » touché AUSSITÔT — le champ perd le focus, le calcul part, et sa réponse refait la
    // colonne des résultats PENDANT que le menu est ouvert. Le 12/11/2026, elle le refermait : sur sa tablette, le
    // propriétaire ne voyait jamais le menu. (Le témoin posé sur l'ancien menu prouve que la réponse l'a bien refait.)
    {
      const c = await b.newContext({ viewport: { width: 1280, height: 654 }, deviceScaleFactor: 1, hasTouch: true, acceptDownloads: true });
      const g = await c.newPage();
      const erreursPage = [];
      g.on('pageerror', (e) => erreursPage.push(e.message));
      await g.goto(`${BASE}/fondations-grues?chantier=${encodeURIComponent('Greenwood')}&nom=${encodeURIComponent('Fondation grue tour GT1')}`);
      await pretEcran(g);
      const CHAMP = '#donnees input[data-chemin="grue"]';
      await g.tap(CHAMP);
      await g.fill(CHAMP, 'Liebherr 172 EC-B');
      await g.evaluate(() => { document.querySelector('#resultat .et-exp').dataset.temoin = 'avant'; });
      await g.tap(B);
      await g.waitForTimeout(2500); // la réponse du moteur est arrivée (≈ 0,3 s au poste de contrôle)
      const m = await g.evaluate((champ) => {
        const ex = document.querySelector('#resultat .et-exp'), l = ex.querySelector('.et-mn-l'), p = l.querySelector('[data-plans]');
        const r = p.getBoundingClientRect(), t = document.elementFromPoint((r.left + r.right) / 2, (r.top + r.bottom) / 2);
        return { refait: !ex.dataset.temoin, ouvert: !l.hidden && l.checkVisibility({ visibilityProperty: true, opacityProperty: true }),
          aria: ex.querySelector('[data-menu]').getAttribute('aria-expanded'), plans: !!t && p.contains(t), grue: document.querySelector(champ).value };
      }, CHAMP);
      verif('exporter · tablette paysage (1 280 × 654, tactile : le format du propriétaire) : une valeur changée puis « Exporter » touché aussitôt — '
        + 'le menu RESTE ouvert quand la réponse du moteur refait les résultats, « Plans PDF » y est atteint ; aucune erreur JavaScript',
      m.refait && m.ouvert && m.aria === 'true' && m.plans && m.grue === 'Liebherr 172 EC-B' && !erreursPage.length, JSON.stringify({ ...m, erreursPage }));
      await g.screenshot({ path: path.join(OUT, 'site_exporter_tab_paysage.png') });
      await c.close();
    }
    // QUITTER l'écran pendant un plan : le message tenu (il ne s'efface pas seul) s'en va avec l'écran — rien ne le redit sur
    // l'écran suivant ; le plan, fini en fond, n'est ni enregistré ni annoncé ; aucune erreur
    {
      const c = await b.newContext({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 1, acceptDownloads: true });
      const g = await c.newPage();
      const erreursPage = [];
      g.on('pageerror', (e) => erreursPage.push(e.message));
      let telecharges = 0;
      g.on('download', () => { telecharges += 1; });
      await g.goto(`${BASE}/fondations-grues?chantier=${encodeURIComponent('Greenwood')}&nom=${encodeURIComponent('Fondation grue tour GT1')}`);
      await pretEcran(g);
      await g.click(B);
      await g.waitForTimeout(150);
      await g.click('#resultat .et-exp-l [data-plans="tous"]');
      await g.waitForTimeout(400);
      const lire = () => g.evaluate(() => { const t = document.getElementById('toast'); return { vu: t.checkVisibility(), texte: t.textContent, chemin: location.pathname }; });
      const avant = await lire();
      // vers un autre module, par le volet des modules : une navigation de l'application, l'écran se démonte
      await g.click('.nav [data-modules]');
      await g.waitForTimeout(300);
      const cible = await g.evaluate(() => { const a = [...document.querySelectorAll('.modpanel a.navitem')].find((x) => !/fondations-grues/.test(x.getAttribute('href') || ''));
        return a ? a.getAttribute('href') : null; });
      await g.click(`.modpanel a.navitem[href="${cible}"]`);
      await g.waitForTimeout(600);
      const apres = await lire();
      await g.waitForTimeout(9000); // le moteur de RBAR finit son calcul, en fond
      const fin = await lire();
      verif('exporter · PC : quitter l\'écran PENDANT un plan — le message tenu s\'en va avec lui ; le plan, fini en fond, n\'est ni enregistré ni annoncé sur '
        + 'l\'écran suivant ; aucune erreur JavaScript',
      avant.vu && /^Plans en cours — /.test(avant.texte) && !!cible && apres.chemin !== avant.chemin && !(apres.vu && /^Plans en cours/.test(apres.texte))
        && !(fin.vu && /^Plans en cours|téléchargé/.test(fin.texte)) && telecharges === 0 && !erreursPage.length,
      JSON.stringify({ avant, cible, apres, fin, telecharges, erreursPage }));
      await c.close();
    }
    console.log(`exporter · durées des plans PDF (ms, du clic au fichier reçu ; processeur du poste de contrôle, pas celui d'une tablette ; `
      + `les étapes vues à l'écran pendant le premier) : ${JSON.stringify(DUREES)}`);
  }

  // ---------------------------------------------------------------- la météo du lieu (Open-Meteo), de bout en bout
  // Le vrai écran, le vrai moteur, la vraie politique de sécurité ; seul Open-Meteo est remplacé : chaque demande vers ses
  // trois adresses est INTERCEPTÉE (page.route) et reçoit une réponse au format documenté du service (la machine n'a pas de
  // réseau, et un contrôle n'appelle jamais le vrai service). Qu'une demande arrive à l'interception prouve que la politique
  // de sécurité la laisse partir : bloquée par connect-src, elle échouerait avant (« Pas de réseau »), sans être vue ici.
  // Le parcours : la cure « Météo du lieu », le clic, l'indicateur « Récupération de la météo… », les appels (adresses,
  // paramètres), les températures reçues (badge, relevé, vues), la maturité recalculée, la note rechargée qui garde tout et
  // se recalcule SANS AUCUN appel, le détail horaire, une correction à la main ; puis les refus — lieu introuvable, réseau
  // coupé, service en panne, dates hors de portée — en message, la note intacte ; au PC, au téléphone et à la tablette.
  //   filtre « meteo »
  if (!FILTRE || FILTRE === 'meteo') {
    const OPEN_METEO = /^https:\/\/(geocoding-api|archive-api|api)\.open-meteo\.com\//;
    const CORS = { 'access-control-allow-origin': '*' };
    const LIEUX = {
      bruxelles: { id: 2800866, name: 'Bruxelles', latitude: 50.85045, longitude: 4.34878, elevation: 28.0, feature_code: 'PPLC', country_code: 'BE',
        admin1_id: 2800867, timezone: 'Europe/Brussels', population: 1019022, country_id: 2802361, country: 'Belgique', admin1: 'Bruxelles-Capitale' },
    };
    // la température d'un jour (°C, au dixième) et d'une heure : déterministes, inventées
    const tJour = (iso) => { const k = Math.round(Date.parse(iso + 'T00:00:00Z') / 864e5); return Math.round((5.5 + 7 * Math.sin(k / 11) + 0.3 * (k % 5)) * 10) / 10; };
    const tHeure = (iso, h) => Math.round((tJour(iso) + 3.5 * Math.sin((h - 9) * Math.PI / 12)) * 10) / 10;
    const jours = (d0, d1) => { const out = []; for (let t = Date.parse(d0 + 'T00:00:00Z'); t <= Date.parse(d1 + 'T00:00:00Z'); t += 864e5) out.push(new Date(t).toISOString().slice(0, 10)); return out; };
    const decale = (iso, n) => new Date(Date.parse(iso + 'T00:00:00Z') + n * 864e5).toISOString().slice(0, 10);
    const fr = (iso) => iso.split('-').reverse().join('/');
    // le faux Open-Meteo : chaque demande journalisée, la réponse tirée de ses paramètres ; « mode » : coupe, panne, lent
    const brancher = async (c, journal, mode) => {
      await c.route(OPEN_METEO, async (route) => {
        const u = new URL(route.request().url());
        journal.push(route.request().url());
        if (mode.lent) await new Promise((r) => setTimeout(r, mode.lent));
        if (mode.coupe) return route.abort('internetdisconnected');
        if (mode.panne) return route.fulfill({ status: 500, headers: CORS, contentType: 'application/json', body: JSON.stringify({ error: true, reason: 'Panne simulée du service' }) });
        // une réponse ÉNORME (8 Mo) : la page ne la lit pas (relecture adverse : elle était lue toute, puis envoyée au moteur)
        if (mode.enorme) return route.fulfill({ status: 200, headers: CORS, contentType: 'application/json', body: `{"bourrage":"${'x'.repeat(8 * 1024 * 1024)}"}` });
        const q = Object.fromEntries(u.searchParams);
        let corps;
        if (u.hostname.startsWith('geocoding-api')) {
          const g = LIEUX[(q.name || '').split(',')[0].trim().toLowerCase()];
          corps = g ? { results: [g], generationtime_ms: 0.61 } : { generationtime_ms: 0.43 };
        } else {
          const js = jours(q.start_date, q.end_date);
          // une archive qui commence le LENDEMAIN du jour demandé (relecture adverse : le relevé glissait d'un jour, sans un mot)
          if (mode.decale && u.hostname.startsWith('archive-api')) js.shift();
          corps = { latitude: 50.85, longitude: 4.35, generationtime_ms: 0.2, utc_offset_seconds: 3600, timezone: 'Europe/Brussels', timezone_abbreviation: 'GMT+1', elevation: 28 };
          if (q.hourly) {
            corps.hourly_units = { time: 'iso8601', [q.hourly]: '°C' };
            corps.hourly = { time: js.flatMap((d) => [...Array(24).keys()].map((h) => `${d}T${String(h).padStart(2, '0')}:00`)), [q.hourly]: js.flatMap((d) => [...Array(24).keys()].map((h) => tHeure(d, h))) };
          } else {
            corps.daily_units = { time: 'iso8601', [q.daily]: '°C' };
            corps.daily = { time: js, [q.daily]: js.map(tJour) };
          }
        }
        return route.fulfill({ status: 200, headers: CORS, contentType: 'application/json', body: JSON.stringify(corps) });
      });
    };
    const preparer = async (w, h, tel) => {
      const c = await b.newContext({ viewport: { width: w, height: h }, deviceScaleFactor: 2, isMobile: tel, hasTouch: tel });
      const journal = [], mode = {};
      await brancher(c, journal, mode);
      await c.addInitScript(() => {
        window.__csp = [];
        document.addEventListener('securitypolicyviolation', (e) => window.__csp.push(`${e.violatedDirective} ${e.blockedURI}`));
      });
      const pg = await c.newPage();
      pg.journal = journal; pg.mode = mode; pg.erreurs = []; pg.ailleurs = [];
      pg.on('pageerror', (e) => pg.erreurs.push(e.message));
      pg.on('console', (m) => { if (m.type() === 'error') pg.erreurs.push(m.text().slice(0, 300)); });
      // aucune autre adresse extérieure n'est jamais demandée
      c.on('request', (r) => { const u = r.url(); if (!u.startsWith(BASE) && !OPEN_METEO.test(u) && !/^(data|blob):/.test(u)) pg.ailleurs.push(u); });
      return pg;
    };
    const MODS = await p.evaluate(async () => (await import('./js/modules.js')).MODULES);
    const ouvrir = async (pg) => {
      const rep = await pg.goto(`${BASE}/${MODS.age.page}?chantier=${encodeURIComponent('Contrôle météo')}&nom=${encodeURIComponent('Dalle R+2')}`);
      await pretEcran(pg);
      return rep;
    };
    const tranquille = (pg) => pg.waitForFunction(() => !document.querySelector('.calcule.on'), null, { timeout: 90000 });
    // (Lot Q, 10/11/2026 : la page est passée à l'établi compact, qui n'ouvre que la PREMIÈRE rubrique — le harnais suit)
    // la rubrique « Températures » (data-sec « tp ») ouverte avant d'en toucher les champs
    const ouvrirTp = async (pg) => {
      if (!(await pg.$eval('#donnees .sec[data-sec="tp"]', (e) => e.classList.contains('open')))) await pg.click('#donnees .sec[data-sec="tp"] > .sechd');
      await pg.waitForTimeout(100);
    };
    const LIGNE_ELT = '.panel.left .phead .et-elt .et-elsel';
    const activer = async (pg, i) => { await pg.click(`${LIGNE_ELT} .et-elt-liste [data-menu]`); await pg.click(`${LIGNE_ELT} .et-elt-liste .et-mn-l [data-activer="${i}"]`); };
    const saisirDate = async (pg, chemin, v) => { await pg.fill(`#donnees input[data-chemin="${chemin}"]`, v); await pg.press(`#donnees input[data-chemin="${chemin}"]`, 'Enter'); await tranquille(pg); };
    const lire = (pg) => pg.evaluate(() => {
      const vis = (e) => !!e && e.checkVisibility({ visibilityProperty: true, opacityProperty: true });
      const b = document.querySelector('#donnees [data-meteo-chemin="temperature/meteo"]');
      const rb = b ? b.getBoundingClientRect() : null;
      const t = document.getElementById('toast');
      const ta = document.querySelector('#donnees textarea[data-chemin="temperature/releve"]');
      const hints = [...document.querySelectorAll('#donnees .hint, #donnees .msg')].filter(vis).map((x) => x.textContent.replace(/\s+/g, ' ').trim());
      return { plan: b ? JSON.parse(b.dataset.meteo) : null, bouton: b ? { vu: vis(b), l: Math.round(rb.width), h: Math.round(rb.height), grise: b.disabled, texte: b.textContent.trim() } : null,
        toast: { vu: vis(t), texte: t.textContent, erreur: t.classList.contains('erreur') }, releve: ta ? ta.value : null, releveVu: vis(ta), hints,
        verdict: document.querySelector('#resultat .verdict')?.textContent.replace(/\s+/g, ' ').trim() || '',
        vues: [...document.querySelectorAll('#vues [data-vue]')].map((x) => x.dataset.vue) };
    });
    // ce que l'œil voit : rien ne déborde, aucun libellé coupé (segments de la cure, bouton, badge)
    const regard = (pg) => pg.evaluate(() => {
      const vis = (e) => e && e.checkVisibility({ visibilityProperty: true, opacityProperty: true });
      const large = (e) => { const r = document.createRange(); r.selectNodeContents(e); return r.getBoundingClientRect().width; };
      const coupes = [...document.querySelectorAll('#donnees .rows .seg.full button, #donnees .btn.meteo > span, #donnees .row > label > span:not(.sym)')]
        .filter(vis).filter((e) => e.scrollWidth > e.clientWidth + 1 || large(e) > e.getBoundingClientRect().width + 0.5).map((e) => e.textContent.trim());
      return { deborde: document.documentElement.scrollWidth > innerWidth, coupes };
    });
    const attendre = (pg, f, ms = 60000) => pg.waitForFunction(f, null, { timeout: ms }).then(() => true, () => false);
    const ligneReleve = (d, src) => { const t = tJour(d); return `${d};${(Number.isInteger(t) ? t.toFixed(1) : String(t)).replace('.', ',')};${src}`; };

    // ------------------------------------------------ au PC
    const g = await preparer(1440, 900, false);
    const rep = await ouvrir(g);
    verif('météo · PC : la page est servie avec la politique de sécurité qui permet les trois adresses d\'Open-Meteo, et elles seules',
      /connect-src 'self' https:\/\/geocoding-api\.open-meteo\.com https:\/\/archive-api\.open-meteo\.com https:\/\/api\.open-meteo\.com;/.test(rep.headers()['content-security-policy'] || ''),
      (rep.headers()['content-security-policy'] || '').slice(0, 200));
    const v20 = (await lire(g)).verdict;
    await ouvrirTp(g);
    await g.click('#donnees button[data-chemin="temperature/mode"][data-valeur="meteo"]');
    await tranquille(g);
    let L = await lire(g);
    verif('météo · PC : « Météo du lieu » ouvre le lieu, les dates et le bouton « Récupérer la météo », visible, sur la largeur du cadre',
      L.plan && L.bouton && L.bouton.vu && L.bouton.l > 250 && L.bouton.h >= 32 && !L.bouton.grise && L.bouton.texte === 'Récupérer la météo'
      && (await g.inputValue('#donnees input[data-chemin="temperature/lieu"]')) === 'Bruxelles, Belgique', JSON.stringify(L.bouton));
    const auj = L.plan.aujourdhui;
    const debut = decale(auj, -10), fin = decale(auj, 18);
    await saisirDate(g, 'temperature/debut', fr(debut));
    await saisirDate(g, 'temperature/fin', fr(fin));
    L = await lire(g);
    const plan = L.plan;
    verif('météo · PC : le plan du bouton suit les dates saisies (archive puis prévisions, 2 jours prolongés au-delà de l\'horizon)',
      plan.debut === debut && plan.fin === fin && plan.appels.map((a) => a.source).join() === 'archive,prevision' && plan.n_prolonges === 2, JSON.stringify(plan).slice(0, 300));
    let m = await regard(g);
    verif('météo · PC : rien ne déborde, aucun libellé coupé (« Météo du lieu », le bouton, les champs Lieu, Début, Fin)', !m.deborde && !m.coupes.length, m.coupes.join(', '));
    // le clic : l'indicateur pendant la récupération (le faux service répond en 0,8 s)
    g.mode.lent = 800;
    await g.click('#donnees [data-meteo-chemin="temperature/meteo"]');
    const pendant = await attendre(g, () => {
      const b = document.querySelector('#donnees [data-meteo-chemin="temperature/meteo"]');
      const c = [...document.querySelectorAll('.calcule')].find((x) => x.checkVisibility() && x.textContent);
      return b && b.disabled && b.textContent.trim() === 'Récupération de la météo…' && b.checkVisibility() && c && c.textContent === 'Récupération de la météo…';
    }, 5000);
    verif('météo · PC : pendant la récupération, le bouton et l\'indicateur disent « Récupération de la météo… » (le bouton ne répond plus)', pendant);
    await tranquille(g);
    g.mode.lent = 0;
    L = await lire(g);
    const nJ = jours(debut, fin).length, nMes = jours(debut, auj).length, nPrev = jours(decale(auj, 1), plan.fin_dispo).length;
    const att = [`https://geocoding-api.open-meteo.com/v1/search?name=Bruxelles%2C+Belgique&count=1&language=fr`]
      .concat(plan.appels.map((a) => `https://${a.source === 'archive' ? 'archive-api' : 'api'}.open-meteo.com/v1/${a.source === 'archive' ? 'archive' : 'forecast'}?latitude=50.85045&longitude=4.34878`
        + `&start_date=${a.debut}&end_date=${a.fin}&timezone=auto&daily=temperature_2m_mean`));
    verif('météo · PC : le navigateur a fait les appels du plan, vers Open-Meteo seulement (géocodage, archive, prévisions ; paramètres encodés) — la politique de sécurité les laisse passer',
      JSON.stringify(g.journal) === JSON.stringify(att) && !g.ailleurs.length, JSON.stringify({ journal: g.journal, att, ailleurs: g.ailleurs }));
    const badge = `Bruxelles, Bruxelles-Capitale, Belgique — ${nMes} j mesurés · ${nPrev} j de prévision · 2 j prolongés`;
    verif('météo · PC : les températures reçues : le badge (lieu trouvé, jours mesurés / prévus / prolongés), la date de récupération, un message',
      L.hints.some((x) => x === badge) && L.hints.some((x) => x.startsWith(`Open-Meteo · récupérée le ${fr(auj)} à `)) && L.toast.vu && !L.toast.erreur
      && /^Météo récupérée/.test(L.toast.texte), JSON.stringify({ hints: L.hints.slice(0, 6), toast: L.toast }));
    const lignes = (L.releve || '').split('\n');
    verif('météo · PC : le relevé reçu est écrit, jour par jour, modifiable (une ligne par jour : date;T;source)',
      L.releveVu && lignes.length === nJ && lignes[0] === ligneReleve(debut, 'mesuré') && lignes[nMes] === ligneReleve(decale(auj, 1), 'prévision')
      && lignes[nJ - 1].endsWith(';prolongé'), JSON.stringify({ n: lignes.length, nJ, l0: lignes[0], att0: ligneReleve(debut, 'mesuré') }));
    verif('météo · PC : la maturité est recalculée (le verdict n\'est plus celui de 20 °C), les vues « Températures » et « Tableau » sont là',
      L.verdict && L.verdict !== v20 && L.vues.join() === 'courbe,temperatures,tableau', JSON.stringify({ v20, v: L.verdict, vues: L.vues }));
    await g.screenshot({ path: path.join(OUT, 'site_meteo_pc.png') });
    // les vues : la courbe des températures et le tableau, vus à l'écran
    await g.click('#vues [data-vue="temperatures"]');
    await g.waitForTimeout(250);
    const courbe = await g.evaluate(() => { const s = [...document.querySelectorAll('.view.on .draw > svg')].find((x) => x.checkVisibility()); const r = s && s.getBoundingClientRect();
      // (Lot Q : la vue a l'en-tête technique de l'établi compact, son titre en capitales ; 24/11/2026 : sa légende n'est plus une
      //  ligne mais le survol de l'en-tête, trois lignes au plus — le harnais suit)
      return { titre: document.querySelector('.view.on .stitle b, .view.on .et-ent .l1 b')?.textContent,
        leg: document.querySelector('.view.on .stitle .leg')?.textContent || document.querySelector('.view.on .et-ent .et-ent-t')?.getAttribute('title'),
        l: r ? Math.round(r.width) : 0, h: r ? Math.round(r.height) : 0 }; });
    verif('météo · PC : la vue « Météo du lieu » montre la courbe des températures reçues, à sa taille, sa légende dit Open-Meteo',
      (courbe.titre || '').toUpperCase() === 'MÉTÉO DU LIEU' && /Open-Meteo/.test(courbe.leg || '') && courbe.l > 400 && courbe.h > 250, JSON.stringify(courbe));
    await g.screenshot({ path: path.join(OUT, 'site_meteo_pc_temperatures.png') });
    await g.click('#vues [data-vue="tableau"]');
    await g.waitForTimeout(250);
    const tab = await g.evaluate(() => { const rows = [...document.querySelectorAll('.view.on .age-tab tbody tr')]; const r0 = rows[0];
      return { n: rows.length, vu: !!r0 && r0.checkVisibility(), cases: r0 ? [...r0.children].map((x) => x.textContent) : [] }; });
    // (Lot Q : le tableau suit le profil jusqu'à l'horizon de la courbe, 28 jours réels au moins — le harnais suit)
    verif('météo · PC : le tableau montre une ligne par jour reçu (date, température, source)',
      tab.n >= nJ && tab.vu && tab.cases[1] === fr(debut) && tab.cases[3] === 'mesuré', JSON.stringify(tab));
    // la note rechargée : tout est gardé, et rien n'est redemandé à Open-Meteo (le calcul se refait hors ligne)
    const nAppels = g.journal.length;
    await g.reload();
    await pretEcran(g);
    await tranquille(g);
    await ouvrirTp(g);
    const R = await lire(g);
    verif('météo · PC : rechargée, la note garde les températures, le badge et la maturité — sans AUCUN nouvel appel (calcul hors ligne)',
      R.releve === L.releve && R.hints.includes(badge) && R.verdict === L.verdict && g.journal.length === nAppels, JSON.stringify({ appels: g.journal.length - nAppels, v: R.verdict }));
    // le détail horaire, à la demande : la position, sans géocodage ; T min h / T max h dans le tableau
    await g.click('#donnees [data-meteo-chemin="temperature/meteo_horaire"]');
    await tranquille(g);
    const hor = g.journal.slice(nAppels);
    await g.click('#vues [data-vue="tableau"]');
    await g.waitForTimeout(250);
    const th = await g.evaluate(() => [...document.querySelectorAll('.view.on .age-tab thead th')].map((x) => x.textContent));
    const t0 = await g.evaluate(() => [...document.querySelector('.view.on .age-tab tbody tr').children].map((x) => x.textContent));
    const hs = [...Array(24).keys()].map((h) => tHeure(debut, h));
    const f1 = (x) => (Math.round(x * 10) / 10).toFixed(1).replace('.', ',').replace('-', '−');
    verif('météo · PC : « Charger le détail horaire » : appels horaires à la position trouvée (sans géocodage) ; le tableau ajoute T min h, T max h',
      hor.length === plan.appels.length && hor.every((u) => /latitude=50\.85045&longitude=4\.34878/.test(u) && /hourly=temperature_2m/.test(u) && !/geocoding/.test(u))
      && th.includes('T min h°C') && th.includes('T max h°C') && t0[4] === f1(Math.min(...hs)) && t0[5] === f1(Math.max(...hs)), JSON.stringify({ hor, th, t0 }));
    await g.screenshot({ path: path.join(OUT, 'site_meteo_pc_tableau.png') });
    // une correction à la main : le calcul la suit, l'écran le dit, la récupération reste
    const corrige = L.releve.replace(/^([^;]+);[^;]+;/, '$1;-4,0;');
    await g.fill('#donnees textarea[data-chemin="temperature/releve"]', corrige);
    await g.evaluate(() => document.activeElement.blur());
    await tranquille(g);
    const C2 = await lire(g);
    verif('météo · PC : une température corrigée à la main recalcule la maturité ; l\'écran dit « corrigées à la main » et garde la récupération',
      C2.releve === corrige && C2.verdict !== R.verdict && C2.hints.some((x) => /corrigées à la main/.test(x)) && C2.hints.includes(badge.replace(`${nMes} j mesurés`, `${nMes} j mesurés`)),
      JSON.stringify({ v: C2.verdict, hints: C2.hints.slice(0, 8) }));
    // les refus : chacun en message, la note intacte
    const refus = async (nom, avant, motif) => {
      const r0 = await lire(g);
      const n0 = g.journal.length;
      await avant();
      await g.click('#donnees [data-meteo-chemin="temperature/meteo"]');
      await tranquille(g);
      await g.waitForTimeout(200);
      const r1 = await lire(g);
      verif(`météo · PC · ${nom} : un message en français, la note intacte (températures et maturité inchangées), jamais une exception`,
        r1.toast.vu && r1.toast.erreur && motif.test(r1.toast.texte) && r1.releve === r0.releve && r1.verdict === r0.verdict && !r1.bouton.grise,
        JSON.stringify({ toast: r1.toast, appels: g.journal.slice(n0) }));
      return g.journal.slice(n0);
    };
    await saisirDate(g, 'temperature/lieu', 'Atlantide');
    const a1 = await refus('lieu introuvable', async () => {}, /^Lieu introuvable : « Atlantide »/);
    verif('météo · PC · lieu introuvable : le géocodage seul est demandé', a1.length === 1 && /geocoding-api.*name=Atlantide/.test(a1[0]), JSON.stringify(a1));
    await g.screenshot({ path: path.join(OUT, 'site_meteo_pc_introuvable.png') });
    await saisirDate(g, 'temperature/lieu', 'Bruxelles, Belgique');
    await refus('réseau coupé', async () => { g.mode.coupe = true; }, /^Pas de réseau : la météo n'a pas pu être récupérée.*hors ligne/);
    g.mode.coupe = false;
    await refus('service en panne', async () => { g.mode.panne = true; }, /^Service météo en panne \(erreur 500 — Panne simulée du service\)/);
    g.mode.panne = false;
    // (relecture adverse) une réponse dont les jours ne sont pas ceux demandés, une réponse énorme : refusées en message
    await refus('archive décalée d\'un jour', async () => { g.mode.decale = true; }, new RegExp(`^Météo refusée — réponse incomplète du service météo : le ${fr(debut)} manque`));
    g.mode.decale = false;
    const aE = await refus('réponse énorme (8 Mo)', async () => { g.mode.enorme = true; }, /^Réponse trop volumineuse du service météo \(plus de 5 Mo\)/);
    g.mode.enorme = false;
    verif('météo · PC · réponse énorme : refusée dès le géocodage, aucun autre appel', aE.length === 1 && /geocoding-api/.test(aE[0]), JSON.stringify(aE));
    // (relecture adverse) un AUTRE coulage ouvert pendant la récupération : la météo allait dans le coulage ouvert au retour —
    // une copie (même lieu, mêmes dates) perdait ses corrections à la main, et celui du clic restait sans météo
    await g.click(`${LIGNE_ELT} [data-dupliquer-index]`);
    await tranquille(g);
    await activer(g, 0);
    await tranquille(g);
    const c1 = await lire(g);
    g.mode.lent = 2500;
    await g.click('#donnees [data-meteo-chemin="temperature/meteo"]');
    await attendre(g, () => !!document.querySelector('#donnees [data-meteo].attente'), 3000);
    await activer(g, 1);
    await attendre(g, () => !document.querySelector('#donnees [data-meteo].attente'), 30000);
    await tranquille(g);
    await g.waitForTimeout(200);
    g.mode.lent = 0;
    const c2 = await lire(g);
    await activer(g, 0);
    await tranquille(g);
    const c1b = await lire(g);
    verif('météo · PC · un autre coulage ouvert pendant la récupération : rien n\'est importé, un message le dit ; la copie ouverte garde ses corrections à la main, le coulage du clic aussi',
      c2.toast.vu && c2.toast.erreur && /^Un autre coulage a été ouvert pendant la récupération/.test(c2.toast.texte) && c2.releve === c1.releve
      && c1b.releve === c1.releve && c2.hints.some((x) => /corrigées à la main/.test(x)), JSON.stringify({ toast: c2.toast, r2: (c2.releve || '').slice(0, 40), r1: (c1.releve || '').slice(0, 40) }));
    // dates hors de portée : le bouton est grisé, le message est écrit dessous — aucun appel
    const n0 = g.journal.length;
    await saisirDate(g, 'temperature/fin', fr(decale(auj, 30)));
    await saisirDate(g, 'temperature/debut', fr(decale(auj, 25)));
    const H = await lire(g);
    const msgVu = await g.evaluate(() => { const m = document.querySelector('#donnees .meteo-bt + .msg.grave'); return !!m && m.checkVisibility() && m.getBoundingClientRect().height > 10 ? m.textContent : ''; });
    verif('météo · PC · dates hors de portée : le bouton grisé, le message (horizon des prévisions) visible dessous, aucun appel',
      H.bouton.grise && /horizon des prévisions/.test(msgVu) && g.journal.length === n0, JSON.stringify({ b: H.bouton, msgVu }));
    await g.screenshot({ path: path.join(OUT, 'site_meteo_pc_hors_portee.png') });
    const csp = await g.evaluate(() => window.__csp);
    // les erreurs attendues : la ressource refusée (réseau coupé) et la réponse 500 de la panne simulée
    const err = g.erreurs.filter((x) => !/Failed to load resource: (net::ERR_INTERNET_DISCONNECTED|the server responded with a status of 500)/.test(x));
    verif('météo · PC : aucune violation de la politique de sécurité, aucune autre adresse extérieure, aucune erreur JavaScript',
      !csp.length && !g.ailleurs.length && !err.length, JSON.stringify({ csp, ailleurs: g.ailleurs, err }));
    await g.context().close();

    // ------------------------------------------------ au téléphone et à la tablette : le même geste, dans l'onglet Données
    for (const [fmt, w, h, tel, nom] of [['téléphone', 390, 844, true, 'tel'], ['tablette portrait', 820, 1180, false, 'tab']]) {
      const t = await preparer(w, h, tel);
      await ouvrir(t);
      if (tel) await t.click('.mtabs [data-onglet="donnees"]');
      await ouvrirTp(t);
      await t.click('#donnees button[data-chemin="temperature/mode"][data-valeur="meteo"]');
      await tranquille(t);
      let M = await lire(t);
      const mm = await regard(t);
      verif(`météo · ${fmt} : la cure « Météo du lieu », le bouton visible et à la taille du doigt, rien ne déborde, aucun libellé coupé`,
        M.bouton && M.bouton.vu && M.bouton.h >= (tel ? 40 : 32) && M.bouton.l >= (tel ? 300 : 250) && !mm.deborde && !mm.coupes.length, JSON.stringify({ b: M.bouton, ...mm }));
      await t.locator('#donnees [data-meteo-chemin="temperature/meteo"]').scrollIntoViewIfNeeded();
      await t.click('#donnees [data-meteo-chemin="temperature/meteo"]');
      await tranquille(t);
      M = await lire(t);
      const n = jours(M.plan.debut, M.plan.fin).length;
      verif(`météo · ${fmt} : récupérée — le badge, la date de récupération et le relevé reçu (${n} j) se lisent dans les données`,
        M.hints.includes(`Bruxelles, Bruxelles-Capitale, Belgique — ${n} j mesurés`) && M.hints.some((x) => x.startsWith('Open-Meteo · récupérée le '))
        && M.releveVu && M.releve.split('\n').length === n && t.journal.length === 3, JSON.stringify({ hints: M.hints.slice(0, 5), appels: t.journal.length }));
      const m2 = await regard(t);
      verif(`météo · ${fmt} : après la récupération, rien ne déborde, aucun libellé coupé`, !m2.deborde && !m2.coupes.length, JSON.stringify(m2));
      await t.locator('#donnees .age-mini').scrollIntoViewIfNeeded();
      await t.screenshot({ path: path.join(OUT, `site_meteo_${nom}_donnees.png`) });
      if (tel) await t.click('.mtabs [data-onglet="dessin"]');
      await t.click('#vues [data-vue="temperatures"]');
      await t.waitForTimeout(300);
      const vue = await t.evaluate(() => { const s = [...document.querySelectorAll('.view.on .draw > svg')].find((x) => x.checkVisibility()); const r = s && s.getBoundingClientRect(); return r ? [Math.round(r.width), Math.round(r.height)] : null; });
      verif(`météo · ${fmt} : la vue des températures reçues est visible, à sa taille`, vue && vue[0] >= (tel ? 300 : 500) && vue[1] > 150, JSON.stringify(vue));
      await t.screenshot({ path: path.join(OUT, `site_meteo_${nom}_temperatures.png`) });
      await t.click('#vues [data-vue="tableau"]');
      await t.waitForTimeout(300);
      const tb = await t.evaluate(() => [...document.querySelectorAll('.view.on .age-tab tbody tr')].filter((x) => x.checkVisibility()).length);
      verif(`météo · ${fmt} : le tableau des jours reçus se voit`, tb >= n, `${tb} / ${n}`);
      await t.screenshot({ path: path.join(OUT, `site_meteo_${nom}_tableau.png`) });
      // le refus au téléphone : réseau coupé → un message visible
      if (tel) {
        await t.click('.mtabs [data-onglet="donnees"]');
        t.mode.coupe = true;
        await t.locator('#donnees [data-meteo-chemin="temperature/meteo"]').scrollIntoViewIfNeeded();
        await t.click('#donnees [data-meteo-chemin="temperature/meteo"]');
        await tranquille(t);
        await t.waitForTimeout(200);
        const T = await lire(t);
        const r = await t.evaluate(() => { const x = document.getElementById('toast').getBoundingClientRect(); return x.right <= innerWidth + 0.5 && x.left >= -0.5 && x.bottom <= innerHeight + 0.5; });
        verif('météo · téléphone · réseau coupé : le message « Pas de réseau » se lit, dans l\'écran ; les températures restent',
          T.toast.vu && T.toast.erreur && /^Pas de réseau/.test(T.toast.texte) && r && T.releve === M.releve, JSON.stringify(T.toast));
        await t.screenshot({ path: path.join(OUT, 'site_meteo_tel_pas_de_reseau.png') });
      }
      const err = t.erreurs.filter((x) => !/Failed to load resource: net::ERR_INTERNET_DISCONNECTED/.test(x));
      verif(`météo · ${fmt} : aucune violation de la politique de sécurité, aucune autre adresse, aucune erreur JavaScript`,
        !(await t.evaluate(() => window.__csp.length)) && !t.ailleurs.length && !err.length, JSON.stringify({ ailleurs: t.ailleurs, err }));
      await t.context().close();
    }
  }

  // ---------------------------------------------------------------- la SONDE du démarrage (js/sonde.js)
  // Une MESURE, fermée par défaut. Sans « ?sonde=1 », l'établi fait EXACTEMENT ce qu'il faisait : aucune marque
  // « stab: » sur la page, aucun message de plus entre la page et le travailleur (les types reçus sont lus sur le vrai
  // Worker), l'adresse du travailleur sans « sonde », le même écran (#donnees, #resultat, au caractère près, comparés
  // à ceux de la page sondée). Avec « ?sonde=1 » : les marques de la page et du travailleur, dans l'ordre du démarrage,
  // l'import du module daté à part de son premier calcul, sans erreur. Poutre (sans numpy) et charges sur plancher
  // (numpy chargé d'emblée), au PC et au téléphone.
  //   filtre « sonde ».
  if (!FILTRE || FILTRE === 'sonde') {
    await p.goto(`${BASE}/`);
    const MODS = await p.evaluate(async () => (await import('./js/modules.js')).MODULES);
    const espion = () => {
      window.__messages = []; window.__travailleurs = [];
      const W = window.Worker;
      window.Worker = class extends W {
        constructor(url, o) {
          super(url, o);
          window.__travailleurs.push(String(url));
          this.addEventListener('message', (ev) => window.__messages.push(ev.data && ev.data.type));
        }
      };
    };
    const charger = async (cle, fmt, sonde) => {
      const tel = fmt === 'téléphone';
      const c = await b.newContext({ viewport: tel ? { width: 390, height: 844 } : { width: 1440, height: 900 }, deviceScaleFactor: 2, isMobile: tel, hasTouch: tel });
      await c.addInitScript(espion);
      const pg = await c.newPage();
      const err = [];
      pg.on('pageerror', (e) => err.push(e.message));
      pg.on('console', (m) => { if (m.type() === 'error') err.push(m.text().slice(0, 300)); });
      await pg.goto(`${BASE}/${MODS[cle].page}${sonde ? '?sonde=1' : ''}`);
      await pretEcran(pg);
      if (sonde) await pg.waitForFunction(() => globalThis.__sonde && performance.getEntriesByName('stab:premier_rendu').length, null, { timeout: 60000 });
      else await pg.waitForTimeout(1500);   // le temps qu'un message de trop arrive, s'il devait arriver
      const echec = await echecEcran(pg);
      const lu = await pg.evaluate((echec) => ({
        echec,
        page: performance.getEntriesByType('mark').filter((m) => m.name.startsWith('stab:')).map((m) => [m.name.slice(5), m.startTime]),
        travailleur: globalThis.__sonde ? globalThis.__sonde.marques.map(([k, t]) => [k, t - performance.timeOrigin]) : null,
        details: globalThis.__sonde ? globalThis.__sonde.details : null,
        sonde: globalThis.__sonde !== undefined,
        types: [...new Set(window.__messages)].sort(), adresses: window.__travailleurs,
        donnees: document.getElementById('donnees').innerHTML, resultat: document.getElementById('resultat').innerHTML,
      }), echec);
      await c.close();
      return { ...lu, err };
    };
    for (const cle of ['poutre', 'plancher']) {
      for (const fmt of ['PC', 'téléphone']) {
        const sans = await charger(cle, fmt, false);
        const avec = await charger(cle, fmt, true);
        const nom = `sonde · ${cle} · ${fmt}`;
        verif(`${nom} : sans « ?sonde=1 », le moteur démarre, aucune marque, aucun message de plus (étape, prêt, réponse), le travailleur à son adresse d'avant`,
          !sans.echec && !sans.page.length && !sans.sonde && JSON.stringify(sans.types) === '["etape","pret","reponse"]'
          && sans.adresses.length === 1 && !/sonde/.test(sans.adresses[0]) && !sans.err.length,
          JSON.stringify({ echec: sans.echec, page: sans.page, types: sans.types, adresses: sans.adresses, err: sans.err }).slice(0, 400));
        verif(`${nom} : avec ou sans la sonde, le même écran (#donnees, #resultat au caractère près)`,
          sans.donnees === avec.donnees && sans.resultat === avec.resultat && sans.donnees.length > 100,
          `${sans.donnees.length}/${avec.donnees.length} · ${sans.resultat.length}/${avec.resultat.length}`);
        // les marques, dans l'ordre du démarrage : la page, puis le travailleur, ramenés à la même origine
        // (14/11/2026 : le moteur est créé AVANT l'ouverture de l'établi — js/app.js, monter() : moteurApp() puis OUVRIR — ;
        //  le harnais attendait l'inverse et ne passait que tant que la création du travailleur restait sous 2 ms : rougi une
        //  fois sur le téléphone, plancher, au parcours complet)
        const P = Object.fromEntries(avec.page), T = Object.fromEntries((avec.travailleur || []).filter(([k]) => !k.startsWith('wasm_')));
        const ordre = [['page', 'moteur_cree'], ['page', 'etabli_debut'], ['trav', 'travailleur_debut'], ['trav', 'manifeste_debut'], ['trav', 'loadPyodide_debut'],
          ['trav', 'loadPyodide_fin'], ['trav', 'empreinte_debut'], ['trav', 'deballage_fin'], ['trav', 'numpy_attendu'], ['trav', 'routeur_importe'],
          ['trav', 'pret'], ['page', 'pret_recu'], ['page', 'requete1_envoyee'], ['trav', 'module_import_debut'], ['trav', 'module_import_fin'],
          ['trav', 'requete1_debut'], ['trav', 'requete1_traitee'], ['trav', 'reponse1_postee'], ['page', 'reponse1_recue'],
          ['page', 'reponse1_appliquee'], ['page', 'premier_rendu']];
        const temps = ordre.map(([o, k]) => (o === 'page' ? P : T)[k]);
        const manque = ordre.filter((_, i) => temps[i] == null).map(([o, k]) => `${o}.${k}`);
        const desordre = ordre.filter((_, i) => i && temps[i] != null && temps[i - 1] != null && temps[i] < temps[i - 1] - 2).map(([o, k]) => `${o}.${k}`);
        const wasm = (avec.travailleur || []).some(([k]) => k.startsWith('wasm_'));
        // plancher (numpy) : chargé D'EMBLÉE, c'est-à-dire parti pendant le démarrage, en parallèle du paquet — avant la
        // fin de son déballage (l'écran annonce sa clé au montage, js/moteur.js annoncer) ; pas à la première requête,
        // après « pret » (revue S4, preuves-numpy-demblee)
        const numpy = cle === 'plancher' ? T.numpy_debut != null && T.numpy_fin != null && T.numpy_import_fin != null && T.deballage_fin != null
          && T.numpy_debut < T.deballage_fin : T.numpy_debut == null;
        verif(`${nom} : avec « ?sonde=1 », les marques de la page et du travailleur dans l'ordre du démarrage (wasm, numpy ${cle === 'plancher' ? "chargé d'emblée, parti avant la fin du déballage du paquet" : 'absent'})`,
          !avec.echec && !manque.length && !desordre.length && wasm && numpy && !avec.err.length,
          JSON.stringify({ echec: avec.echec, manque, desordre, wasm, numpy, numpy_debut: T.numpy_debut, deballage_fin: T.deballage_fin, pret: T.pret, err: avec.err }).slice(0, 500));
        const D = avec.details || {};
        verif(`${nom} : la sonde sépare l'import du module de son premier calcul, sans erreur, et mesure une requête ordinaire`,
          !D.import_erreur && !D.sonde_erreur && D.modules_apres_module > D.modules_apres_routeur && D.calculer_ms > 0 && D.cles_ms > 0
          && JSON.stringify(avec.types) === '["etape","pret","reponse","sonde"]', JSON.stringify({ ...D, types: avec.types }).slice(0, 400));
      }
    }
  }

  // ---------------------------------------------------------------- l'enregistrement, vu à l'écran
  // Un échec d'enregistrement se LIT à toutes les largeurs (1 440, 1 280, 820 et 390 px) : l'indicateur .et-enr — la
  // barre du haut au PC et à la tablette, la 2ᵉ ligne de l'en-tête au téléphone — passe au rouge, en entier, et y RESTE
  // (au-delà des 7 s d'un message éphémère) ; le message #et-alerte le dit une fois, avec « Exporter .stab », qui
  // exporte bien la note ; fermé, il ne revient pas à chaque saisie ; une écriture qui réussit efface tout. Défaut d'avant :
  // la charte cachait le texte (.saved .txt) sous 1 360 px — à 1 280 et 820 px, une coche grise, muette ; au téléphone,
  // rien tant que le menu restait fermé. Puis la mémoire des notes ABÎMÉE : jamais réécrite sans que son texte soit
  // copié à part ; la copie impossible, rien n'est écrit et l'écran le dit ; l'accueil le signale et rend le texte tel quel.
  // Au téléphone (390 et 360 px, poutre et plancher), la 2ᵉ ligne de l'en-tête tient entre le retour et la pastille de la
  // note : l'échec y écrit « Non enregistré » seul, entier, dans sa colonne, jamais sous la pastille — même la plus large
  // que le moteur écrit (PASTILLE_LA_PLUS_LARGE) ; la raison est dans le title, le message, et le menu ⋯, dont l'entrée
  // rouvre le message. Défaut d'avant (relecture du lot 0 bis) : « Non enregistré : stockage plein » passait SOUS la
  // pastille « À compléter » du plancher à 390 px, et « … mémoire illisible » sous toute pastille à 360 px.
  //   filtre « enregistrement »
  if (!FILTRE || FILTRE === 'enregistrement') {
    const fs = require('fs');
    await p.goto(`${BASE}/`);
    const MODS = await p.evaluate(async () => (await import('./js/modules.js')).MODULES);
    const CLE = 'stab.notes.v1', PREFIXE = 'stab.notes.v1.illisible.';
    // la pastille de la note la plus large que l'en-tête du téléphone puisse porter : un statut sans taux. COPIE NOMMÉE de
    // api_web/commun.py, STATUTS["x"] ; tests/test_site_web.py la lie (elle est le plus long des statuts sans taux).
    const PASTILLE_LA_PLUS_LARGE = 'Calcul impossible';
    // la mémoire d'un bureau, abîmée : 30 notes, le JSON tronqué d'un octet (la mesure du jury)
    const trente = {};
    for (let i = 0; i < 30; i++) {
      const id = `abime${String(i).padStart(2, '0')}`;
      trente[id] = { id, module: 'poutre', nom: `Poutre P${i + 1}`, chantier: 'Réalex', dossier: 'Fondations', indice: 'A', cree: 1762500000000 + i,
        modifie: 1762500000000 + i, etat: null, resume: { taux: 40 + i, niveau: 'p' }, vignette: '' };
    }
    const ABIME = JSON.stringify(trente).slice(0, -1);
    const ouvrirContexte = async (w, h, tel, tactile, init) => {
      const c = await b.newContext({ viewport: { width: w, height: h }, deviceScaleFactor: 2, isMobile: tel, hasTouch: tactile, acceptDownloads: true });
      if (init) await c.addInitScript(init);
      const pg = await c.newPage();
      pg.erreurs = [];
      pg.on('pageerror', (e) => pg.erreurs.push(e.message));
      pg.on('console', (m) => { if (m.type() === 'error' && !/enregistrement impossible|copie de la mémoire/.test(m.text())) pg.erreurs.push(m.text().slice(0, 300)); });
      return pg;
    };
    const demarre = async (pg, o) => {
      await pretEcran(pg, o);
      return echecEcran(pg);
    };
    const calmePg = (pg) => pg.waitForFunction(() => !document.querySelector('.calcule.on'), null, { timeout: 60000 });
    // une saisie dans le premier champ numérique VISIBLE des données (une valeur qui change à chaque appel)
    let saisies = 0;
    const saisir = async (pg) => {
      const sel = await pg.evaluate(() => {
        const e = [...document.querySelectorAll('#donnees input[data-sorte="nombre"]:not([disabled])')].find((x) => x.checkVisibility());
        return e ? e.dataset.chemin : null;
      });
      if (!sel) return false;
      const champ = `#donnees input[data-chemin="${sel}"]`;
      const v = Number(String(await pg.inputValue(champ)).replace(/\s/g, '').replace(',', '.')) || 10;
      await pg.fill(champ, String(Math.round(v * (1.01 + 0.01 * (++saisies % 5)) * 100) / 100).replace('.', ','));
      await pg.press(champ, 'Enter');
      await calmePg(pg);
      await pg.waitForTimeout(150);
      return true;
    };
    // ce que l'œil voit de l'indicateur VISIBLE à ce format (il y en a un, et un seul) : son état, son texte LU (innerText :
    // ce que les règles laissent voir, pas ce que le DOM garde), entier (ni caché, ni coupé par un parent, ni couvert),
    // dans sa colonne au téléphone (entre le retour et la pastille), sa couleur comparée à celle de --nok ; le message ; et
    // l'entrée du menu ⋯ qui dit l'échec en entier
    const lireEnr = (pg) => pg.evaluate(() => {
      const vu = (e) => !!e && e.checkVisibility({ visibilityProperty: true, opacityProperty: true });
      const vis = [...document.querySelectorAll('.et-enr')].filter(vu);
      const e = vis[0];
      const t = e ? e.querySelector('.et-enr-txt') : null;
      const sonde = document.createElement('span'); sonde.style.color = 'var(--nok)'; document.body.appendChild(sonde);
      const rouge = getComputedStyle(sonde).color; sonde.remove();
      let entier = false, couvert = [], boite = null, colonne = true;
      if (t && vu(t)) {
        const rg = document.createRange(); rg.selectNodeContents(t);
        const r = rg.getBoundingClientRect();
        boite = { l: Math.round(r.width), h: Math.round(r.height), g: Math.round(r.left), d: Math.round(r.right), y: Math.round(r.top) };
        // le texte entier dans chaque parent qui rogne, et dans la fenêtre
        entier = r.width > 20 && r.height > 6 && r.left >= -0.5 && r.right <= innerWidth + 0.5 && r.top >= -0.5 && r.bottom <= innerHeight + 0.5
          && t.scrollWidth <= t.clientWidth + 1;
        for (let a = t.parentElement; a && entier; a = a.parentElement) {
          if (getComputedStyle(a).overflow === 'visible') continue;
          const q = a.getBoundingClientRect();
          if (r.left < q.left - 0.5 || r.right > q.right + 0.5 || r.top < q.top - 0.5 || r.bottom > q.bottom + 0.5) entier = false;
        }
        // rien ne le couvre : trois points du texte VU (rogné par ses parents, s'il l'est) appartiennent à l'indicateur
        let g = r.left, d = r.right;
        for (let a = t; a; a = a.parentElement) {
          if (getComputedStyle(a).overflow === 'visible') continue;
          const q = a.getBoundingClientRect();
          g = Math.max(g, q.left); d = Math.min(d, q.right);
        }
        for (const x of [g + 3, (g + d) / 2, d - 3]) {
          const f = document.elementFromPoint(x, (r.top + r.bottom) / 2);
          if (!f || !f.closest('.et-enr')) couvert.push(f ? (f.id || f.className || f.tagName).toString().slice(0, 30) : 'rien');
        }
        // au téléphone, l'indicateur entier reste dans sa colonne (.mtop .t), sans déborder vers la pastille
        const col = e.closest('.mtop .t');
        if (col) {
          const q = col.getBoundingClientRect(), ri = e.getBoundingClientRect();
          colonne = ri.left >= q.left - 0.5 && ri.right <= q.right + 0.5;
        }
      }
      const chip = document.getElementById('chip-m');
      const mi = document.querySelector('[data-revoir-alerte]');
      const rmi = mi && vu(mi) ? mi.getBoundingClientRect() : null;
      const al = document.getElementById('et-alerte');
      const bt = al && al.querySelector('.et-alerte-stab');
      const ra = al && vu(al) ? al.getBoundingClientRect() : null;
      const rb = bt && vu(bt) ? bt.getBoundingClientRect() : null;
      // la couleur de ce qui s'écrit : chaque élément VU qui porte du texte (pas seulement le conteneur — une règle de la
      // charte peut repeindre un <span> intérieur)
      const porteurs = (x) => [x, ...x.querySelectorAll('*')].filter((y) => vu(y) && [...y.childNodes].some((n) => n.nodeType === 3 && n.textContent.trim()));
      const couleurs = (x) => (x ? porteurs(x).map((y) => getComputedStyle(y).color) : []);
      const enRouge = (x) => { const c = couleurs(x); return c.length > 0 && c.every((y) => y === rouge); };
      return { visibles: vis.length, etat: e ? e.dataset.enr : null, texte: t ? t.innerText : null, titre: e ? e.title : '', entier, couvert, colonne, boite,
        rouge: enRouge(t), couleur: [...new Set(couleurs(t))].join(' / '),
        pastille: chip && vu(chip) ? `${chip.textContent} · ${Math.round(chip.getBoundingClientRect().width)} px` : '',
        menu: { cache: !mi || mi.hidden, vu: !!rmi, texte: mi ? mi.innerText : null, h: rmi ? Math.round(rmi.height) : 0,
          rouge: enRouge(mi) },
        alerte: ra ? { texte: al.querySelector('.et-alerte-txt').textContent, info: al.classList.contains('et-info'),
          dedans: ra.left >= -0.5 && ra.right <= innerWidth + 0.5 && ra.top >= -0.5 && ra.bottom <= innerHeight + 0.5,
          bouton: rb ? { texte: bt.textContent.trim(), h: Math.round(rb.height), l: Math.round(rb.width) } : null } : null,
        deborde: document.documentElement.scrollWidth > innerWidth };
    });
    // un établi ouvert sans note (TOUT module depuis le 10/11/2026 — c'était l'établi compact seul) : rien n'est écrit tant
    // qu'on ne modifie rien — la mémoire reste à l'octet, l'indicateur dit « Pas encore enregistré » ; la première saisie
    // écrit (ou échoue)
    const ecrireAlaSaisie = async (pg, nom) => {
      if (!(await pg.evaluate(() => !new URLSearchParams(location.search).get('note')))) return;
      const avant = await lireMemoire(pg), e0 = await lireEnr(pg);
      verif(`${nom} : à l'ouverture, RIEN n'est écrit (ni note, ni copie) et l'indicateur dit « Pas encore enregistré »`,
        avant.principal === ABIME && !Object.keys(avant.copies).length && e0.etat === 'neuf' && e0.texte === 'Pas encore enregistré',
        JSON.stringify({ copies: Object.keys(avant.copies).length, etat: e0.etat, texte: e0.texte }));
      verif(`${nom} : une saisie part au moteur`, await saisir(pg));
    };
    const lireMemoire = (pg) => pg.evaluate((k) => {
      const out = { principal: localStorage.getItem(k), copies: {} };
      for (let i = 0; i < localStorage.length; i++) { const c = localStorage.key(i); if (c.startsWith(k + '.illisible.')) out.copies[c] = localStorage.getItem(c); }
      return out;
    }, CLE);
    const telechargement = async (pg, sel) => {
      const [dl] = await Promise.all([pg.waitForEvent('download', { timeout: 15000 }), pg.click(sel)]);
      return { nom: dl.suggestedFilename(), texte: fs.readFileSync(await dl.path(), 'utf8') };
    };

    // ------------------------------------------------ 1. le stockage plein, aux quatre largeurs, et au téléphone de 360 px
    // (la poutre ; le plancher, dont la pastille « À compléter » est la plus large des pastilles d'ouverture)
    // CE QUI SE LIT : la barre du haut (PC, tablette) dit l'échec EN ENTIER ; la 2ᵉ ligne du téléphone, « Non enregistré »
    for (const [fmt, w, h, tel, tactile, attendre, mod] of [['PC 1440', 1440, 900, false, false, true, 'poutre'],
      ['portable 1280', 1280, 800, false, false, false, 'poutre'], ['tablette 820', 820, 1180, false, true, false, 'poutre'],
      ['téléphone 390', 390, 844, true, true, true, 'poutre'], ['téléphone 390', 390, 844, true, true, false, 'plancher'],
      ['téléphone 360', 360, 780, true, true, false, 'plancher'], ['téléphone 360', 360, 780, true, true, false, 'poutre']]) {
      const nom = `enregistrement · ${mod} · ${fmt}`;
      const lu = tel ? 'Non enregistré' : 'Non enregistré : stockage plein';
      const pg = await ouvrirContexte(w, h, tel, tactile);
      try {
        const ko0 = await demarre(pg, { apres: await ouvrir(pg, `${BASE}/${MODS[mod].page}?nom=${encodeURIComponent(`Essai d'enregistrement · ${fmt}`)}&chantier=R%C3%A9alex`) });
        verif(`${nom} : le moteur démarre`, !ko0, ko0);
        let e = await lireEnr(pg);
        verif(`${nom} : l'indicateur d'enregistrement est visible, un seul, « enregistré » après le premier calcul`,
          e.visibles === 1 && e.etat === 'ok' && e.entier && /\d{2}:\d{2}/.test(e.texte) && !e.alerte, JSON.stringify(e));
        // le stockage devient plein : chaque écriture lève l'exception du navigateur
        await pg.evaluate(() => {
          window.__setItem = Storage.prototype.setItem;
          Storage.prototype.setItem = function () { throw new DOMException('Le quota est dépassé', 'QuotaExceededError'); };
        });
        verif(`${nom} : une saisie part au moteur`, await saisir(pg));
        e = await lireEnr(pg);
        verif(`${nom} : l'ÉCHEC se lit — « ${lu} », visible, entier, non couvert${tel ? ', dans sa colonne' : ''}, en rouge ; la raison au survol`,
          e.visibles === 1 && e.etat === 'echec' && e.texte === lu && e.entier && !e.couvert.length && e.colonne && e.rouge && !e.deborde
          && e.titre === 'Non enregistré : le stockage de ce navigateur est plein', JSON.stringify(e));
        verif(`${nom} : le message le dit, dans l'écran, avec « Exporter .stab »`,
          e.alerte && !e.alerte.info && e.alerte.dedans && /^Non enregistré : le stockage de ce navigateur est plein\./.test(e.alerte.texte)
          && e.alerte.bouton && e.alerte.bouton.texte === 'Exporter .stab' && e.alerte.bouton.h >= (tactile ? 44 : 24), JSON.stringify(e.alerte));
        await pg.screenshot({ path: path.join(OUT, `site_enregistrement_echec_${mod}_${fmt.split(' ')[1]}.png`) });
        if (attendre) {
          // persistant : bien après les 7 s d'un message éphémère
          await pg.waitForTimeout(7600);
          const e2 = await lireEnr(pg);
          verif(`${nom} : 7,6 s plus tard, l'échec et le message sont toujours là`, e2.etat === 'echec' && e2.entier && e2.rouge && e2.alerte, JSON.stringify(e2));
        }
        // « Exporter .stab » : la note entière, rechargeable
        const f = await telechargement(pg, '#et-alerte .et-alerte-stab');
        let stab = null;
        try { stab = JSON.parse(f.texte); } catch (x) { /* dit plus bas */ }
        verif(`${nom} : « Exporter .stab » du message exporte la note (son état de calcul compris)`,
          /\.stab$/.test(f.nom) && stab && stab.format === 'stab' && stab.note && stab.note.module === mod && stab.note.etat && typeof stab.note.etat === 'object',
          `${f.nom} · ${f.texte.replace(/\s+/g, ' ').slice(0, 80)}`);
        // fermé, le message ne revient pas à la saisie suivante ; l'indicateur, lui, reste rouge
        await pg.click('#et-alerte [data-fermer-alerte]');
        await saisir(pg);
        e = await lireEnr(pg);
        verif(`${nom} : le message fermé ne revient pas à chaque saisie ; l'indicateur reste rouge`, !e.alerte && e.etat === 'echec' && e.entier && e.rouge, JSON.stringify(e));
        if (tel) {
          // la raison, au doigt : le menu ⋯ dit l'échec EN ENTIER (une entrée de 44 px au moins, en rouge), et la toucher
          // rouvre le message, avec « Exporter .stab »
          await pg.click('#menu-m');
          await pg.waitForTimeout(150);
          const e1 = await lireEnr(pg);
          verif(`${nom} : le menu ⋯ dit l'échec en entier — « Non enregistré : stockage plein », en rouge, une cible du doigt`,
            e1.menu.vu && e1.menu.texte === 'Non enregistré : stockage plein' && e1.menu.h >= 44 && e1.menu.rouge, JSON.stringify(e1.menu));
          await pg.screenshot({ path: path.join(OUT, `site_enregistrement_echec_${mod}_${fmt.split(' ')[1]}_menu.png`), clip: { x: 0, y: 0, width: w, height: 420 } });
          await pg.click('[data-revoir-alerte]');
          await pg.waitForTimeout(150);
          const e2 = await lireEnr(pg);
          const menuFerme = await pg.evaluate(() => document.getElementById('mmenu').hidden);
          verif(`${nom} : le toucher rouvre le message (la raison, « Exporter .stab ») et referme le menu`,
            menuFerme && e2.alerte && !e2.alerte.info && e2.alerte.dedans && /^Non enregistré : le stockage de ce navigateur est plein\./.test(e2.alerte.texte)
            && e2.alerte.bouton && e2.alerte.bouton.texte === 'Exporter .stab' && e2.alerte.bouton.h >= 44, JSON.stringify(e2.alerte));
          await pg.click('#et-alerte [data-fermer-alerte]');
          // la pastille la plus large que le moteur écrive (un statut sans taux) : l'échec reste entier, dans sa colonne,
          // jamais dessous (la pastille reprend son texte à la réponse suivante)
          await pg.evaluate((t) => { const c = document.getElementById('chip-m'); c.textContent = t; c.hidden = false; }, PASTILLE_LA_PLUS_LARGE);
          const e3 = await lireEnr(pg);
          verif(`${nom} : sous la pastille la plus large (« ${PASTILLE_LA_PLUS_LARGE} »), « Non enregistré » reste entier, dans sa colonne, non couvert`,
            e3.etat === 'echec' && e3.texte === lu && e3.entier && !e3.couvert.length && e3.colonne && e3.rouge, JSON.stringify(e3));
          await pg.screenshot({ path: path.join(OUT, `site_enregistrement_echec_${mod}_${fmt.split(' ')[1]}_pastille.png`), clip: { x: 0, y: 0, width: w, height: 120 } });
          if (w === 360) {
            // plus étroit encore (320 px, hors des formats du bureau) : la place manque, le texte se termine par « … » —
            // dans sa colonne, en rouge, jamais sous la pastille
            await pg.setViewportSize({ width: 320, height: h });
            await pg.waitForTimeout(150);
            const e4 = await lireEnr(pg);
            verif(`${nom} : à 320 px sous la même pastille, « Non enregistré » peut finir par « … » mais reste dans sa colonne, en rouge, non couvert`,
              e4.etat === 'echec' && e4.texte === lu && !e4.couvert.length && e4.colonne && e4.rouge && !e4.deborde, JSON.stringify(e4));
            await pg.screenshot({ path: path.join(OUT, `site_enregistrement_echec_${mod}_320_pastille.png`), clip: { x: 0, y: 0, width: 320, height: 120 } });
            await pg.setViewportSize({ width: w, height: h });
          }
        }
        // le stockage revient : une écriture réussie efface l'échec
        await pg.evaluate(() => { Storage.prototype.setItem = window.__setItem; });
        await saisir(pg);
        e = await lireEnr(pg);
        verif(`${nom} : le stockage revenu, la saisie suivante s'enregistre et l'indicateur le dit (et le menu ⋯ ne dit plus d'échec)`,
          e.etat === 'ok' && e.entier && !e.rouge && !e.alerte && e.menu.cache, JSON.stringify(e));
        verif(`${nom} : aucune erreur JavaScript`, !pg.erreurs.length, pg.erreurs.join(' | ').slice(0, 300));
      } catch (x) { verif(`${nom} : le parcours va au bout`, false, String(x.message).split('\n')[0]); }
      await pg.context().close();
    }

    // ------------------------------------------------ 2. la mémoire des notes abîmée, et sa copie impossible
    // (chaque copie « stab.notes.v1.illisible.* » est refusée par le navigateur ; les autres écritures passent)
    const refuserCopies = () => {
      const o = Storage.prototype.setItem;
      Storage.prototype.setItem = function (k, v) {
        if (String(k).startsWith('stab.notes.v1.illisible.')) throw new DOMException('Le quota est dépassé', 'QuotaExceededError');
        return o.call(this, k, v);
      };
    };
    for (const [fmt, w, h, tel, mod] of [['PC', 1440, 900, false, 'poutre'], ['téléphone', 390, 844, true, 'poutre'], ['téléphone 360', 360, 780, true, 'plancher']]) {
      const nom = `mémoire abîmée, copie impossible · ${mod} · ${fmt}`;
      const lu = tel ? 'Non enregistré' : 'Non enregistré : mémoire illisible';
      const pg = await ouvrirContexte(w, h, tel, tel, refuserCopies);
      try {
        await ouvrir(pg, `${BASE}/`);
        await pg.evaluate(([k, v]) => localStorage.setItem(k, v), [CLE, ABIME]);
        const ko0 = await demarre(pg, { apres: await ouvrir(pg, `${BASE}/${MODS[mod].page}`) });
        verif(`${nom} : le moteur démarre`, !ko0, ko0);
        await ecrireAlaSaisie(pg, nom);
        const e = await lireEnr(pg);
        const mem = await lireMemoire(pg);
        verif(`${nom} : RIEN n'est écrit — la mémoire abîmée reste à l'octet, aucune copie`, mem.principal === ABIME && !Object.keys(mem.copies).length,
          `${(mem.principal || '').length} caractères · ${Object.keys(mem.copies).length} copie(s)`);
        verif(`${nom} : l'écran le dit — « ${lu} », en rouge, entier, non couvert${tel ? ', dans sa colonne' : ''} ; le message « Non enregistré : la mémoire des notes est illisible » avec « Exporter .stab »`,
          e.etat === 'echec' && e.texte === lu && e.entier && !e.couvert.length && e.colonne && e.rouge && e.titre === 'Non enregistré : la mémoire des notes est illisible'
          && e.alerte && e.alerte.texte.startsWith('Non enregistré : la mémoire des notes est illisible.') && e.alerte.bouton && e.alerte.bouton.texte === 'Exporter .stab',
          JSON.stringify(e));
        if (tel) {
          await pg.click('#et-alerte [data-fermer-alerte]');
          await pg.click('#menu-m');
          await pg.waitForTimeout(150);
          const e1 = await lireEnr(pg);
          verif(`${nom} : le menu ⋯ dit l'échec en entier — « Non enregistré : mémoire illisible »`,
            e1.menu.vu && e1.menu.texte === 'Non enregistré : mémoire illisible' && e1.menu.h >= 44 && e1.menu.rouge, JSON.stringify(e1.menu));
          await pg.click('[data-revoir-alerte]');
          await pg.waitForTimeout(150);
          const e2 = await lireEnr(pg);
          verif(`${nom} : le toucher rouvre le message de la mémoire illisible`,
            e2.alerte && e2.alerte.texte.startsWith('Non enregistré : la mémoire des notes est illisible.') && e2.alerte.bouton, JSON.stringify(e2.alerte));
        }
        await pg.screenshot({ path: path.join(OUT, `site_enregistrement_illisible_${mod}_${tel ? 'tel' + w : 'pc'}.png`) });
        // l'accueil : il le signale et rend le texte brut, tel quel
        await ouvrir(pg, `${BASE}/`);
        await pg.waitForTimeout(300);
        const a = await pg.evaluate(() => {
          const z = document.getElementById('et-memoire');
          const r = z.getBoundingClientRect();
          return { vu: z.checkVisibility({ visibilityProperty: true, opacityProperty: true }), texte: z.textContent, h: Math.round(r.height), haut: Math.round(r.top),
            date: document.getElementById('date').textContent, deborde: document.documentElement.scrollWidth > innerWidth };
        });
        verif(`${nom} : l'accueil signale la mémoire illisible (ses notes ne s'affichent pas, rien n'est effacé)`,
          a.vu && /mémoire des notes de ce navigateur est illisible/.test(a.texte) && /illisible/.test(a.date) && !a.deborde && a.haut < 400, JSON.stringify(a));
        const f = await telechargement(pg, '#et-memoire [data-texte-brut]');
        verif(`${nom} : l'accueil rend le texte de la mémoire abîmée, à l'octet`, f.texte === ABIME && /\.txt$/.test(f.nom), `${f.nom} · ${f.texte.length} caractères`);
        await pg.screenshot({ path: path.join(OUT, `site_accueil_memoire_illisible_${tel ? 'tel' + w : 'pc'}.png`) });
        verif(`${nom} : aucune erreur JavaScript`, !pg.erreurs.length, pg.erreurs.join(' | ').slice(0, 300));
      } catch (x) { verif(`${nom} : le parcours va au bout`, false, String(x.message).split('\n')[0]); }
      await pg.context().close();
    }

    // ------------------------------------------------ 3. la mémoire abîmée, copiée : la note s'écrit, le texte survit
    {
      const nom = 'mémoire abîmée, copiée';
      const pg = await ouvrirContexte(1440, 900, false, false);
      try {
        await ouvrir(pg, `${BASE}/`);
        await pg.evaluate(([k, v]) => localStorage.setItem(k, v), [CLE, ABIME]);
        const ko0 = await demarre(pg, { apres: await ouvrir(pg, `${BASE}/${MODS.poutre.page}`) });
        verif(`${nom} : le moteur démarre`, !ko0, ko0);
        await ecrireAlaSaisie(pg, nom);
        const e = await lireEnr(pg);
        const mem = await lireMemoire(pg);
        const copies = Object.entries(mem.copies);
        let principal = null;
        try { principal = JSON.parse(mem.principal); } catch (x) { /* dit plus bas */ }
        verif(`${nom} : le texte d'origine est copié à part, à l'octet, une fois ; la note s'écrit dans une mémoire neuve`,
          copies.length === 1 && copies[0][1] === ABIME && principal && Object.keys(principal).length === 1, `${copies.length} copie(s) · ${mem.principal && mem.principal.slice(0, 60)}`);
        verif(`${nom} : l'écran dit « enregistré », et une fois que la mémoire était illisible et que son texte est gardé`,
          e.etat === 'ok' && e.alerte && e.alerte.info && /était illisible/.test(e.alerte.texte) && !e.alerte.bouton, JSON.stringify(e));
        await saisir(pg);
        const mem2 = await lireMemoire(pg);
        verif(`${nom} : la saisie suivante ne copie rien de plus`, Object.keys(mem2.copies).length === 1, Object.keys(mem2.copies).join(', '));
        await pg.close();
        verif(`${nom} : aucune erreur JavaScript`, !pg.erreurs.length, pg.erreurs.join(' | ').slice(0, 300));
        // l'accueil, aux trois formats : la copie est signalée et se télécharge
        for (const [fmt, w, h, tel] of [['PC', 1440, 900, false], ['tablette', 820, 1180, false], ['téléphone', 390, 844, true]]) {
          const c2 = await b.newContext({ viewport: { width: w, height: h }, deviceScaleFactor: 2, isMobile: tel, hasTouch: fmt !== 'PC', acceptDownloads: true,
            storageState: await pg.context().storageState() });
          const g = await c2.newPage();
          await ouvrir(g, `${BASE}/`);
          await g.waitForTimeout(300);
          const a = await g.evaluate(() => {
            const z = document.getElementById('et-memoire'), bt = z.querySelector('[data-copie]');
            const r = z.getBoundingClientRect(), rb = bt ? bt.getBoundingClientRect() : null;
            return { vu: z.checkVisibility({ visibilityProperty: true, opacityProperty: true }), texte: z.textContent.replace(/\s+/g, ' ').slice(0, 160),
              haut: Math.round(r.top), dedans: r.left >= 0 && r.right <= innerWidth, bouton: rb ? Math.round(rb.height) : 0, notes: document.querySelectorAll('#recentes .rcard').length,
              deborde: document.documentElement.scrollWidth > innerWidth };
          });
          verif(`${nom} · accueil ${fmt} : la copie gardée à part est signalée, dans l'écran, son bouton à la taille du ${tel ? 'doigt' : 'pointeur'}`,
            a.vu && /gardée à part/.test(a.texte) && a.dedans && !a.deborde && a.haut < 400 && a.bouton >= (tel ? 44 : 24) && a.notes === 1, JSON.stringify(a));
          const f = await telechargement(g, '#et-memoire [data-copie]');
          verif(`${nom} · accueil ${fmt} : la copie se télécharge, à l'octet`, f.texte === ABIME, `${f.nom} · ${f.texte.length} caractères`);
          await g.screenshot({ path: path.join(OUT, `site_accueil_memoire_copie_${fmt === 'téléphone' ? 'tel' : fmt.toLowerCase()}.png`) });
          await c2.close();
        }
      } catch (x) { verif(`${nom} : le parcours va au bout`, false, String(x.message).split('\n')[0]); }
      await pg.context().close();
    }
  }

  // ---------------------------------------------------------------- ouvrir un calcul n'écrit rien (décision D1), TOUS les modules
  // (10/11/2026 ; c'était la poutre et la dalle seules — une relecture extérieure : « dès qu'il ouvrait un module, ça faisait
  // une note »). Ce que l'œil voit et ce que la mémoire garde :
  //  1. aux trois formats, chaque carte de l'accueil est un LIEN vers le calcul, que rien n'intercepte ;
  //  2. au PC, CHAQUE module (les masqués par leur page) : ouvert, rien n'est écrit (moteur prêt + 1,5 s), l'adresse reste
  //     sans ?note=, l'étiquette dit « Non enregistrée », l'indicateur « Pas encore enregistré », et « Enregistrer comme
  //     note… » est là, à sa taille ;
  //  3. « Enregistrer comme note… » aux trois formats (barre du haut ; menu ⋯ au téléphone) : la fenêtre tient dans l'écran,
  //     nomme, range, écrit UNE note ; l'adresse prend ?note= ; l'étiquette dit « Indice A » ;
  //  4. une saisie écrit la note ; rechargée, la même note, la même valeur ;
  //  5. rouvrir une note sans la modifier ne change pas sa date ; l'indice réel (C) dans l'en-tête, aux trois formats ; la
  //     première modification la date ;
  //  6. un lien ?note= vers une note ABSENTE : le message le dit, avec « Importer .stab » (qui ouvre bien le fichier choisi),
  //     et rien n'est créé ; une note d'un AUTRE module s'ouvre par la page de son module.
  //   filtre « ouverture »
  if (!FILTRE || FILTRE === 'ouverture') {
    const fs = require('fs');
    await p.goto(`${BASE}/`);
    const MODS = await p.evaluate(async () => (await import('./js/modules.js')).MODULES);
    const ctxO = async (w, h, tel, tactile = tel) => {
      const c = await b.newContext({ viewport: { width: w, height: h }, deviceScaleFactor: 2, isMobile: tel, hasTouch: tactile, acceptDownloads: true });
      const pg = await c.newPage();
      pg.erreurs = [];
      pg.on('pageerror', (e) => pg.erreurs.push(e.message));
      pg.on('console', (m) => { if (m.type() === 'error') pg.erreurs.push(m.text().slice(0, 300)); });
      return pg;
    };
    const pretO = async (pg, o) => {
      await pretEcran(pg, o);
      await pg.waitForFunction(() => !document.querySelector('.calcule.on'), null, { timeout: 60000 });
      return echecEcran(pg);
    };
    const notesO = (pg) => pg.evaluate(() => { try { return JSON.parse(localStorage.getItem('stab.notes.v1') || '{}'); } catch (e) { return null; } });
    // l'en-tête VU à ce format : l'étiquette de la barre du haut, la 2ᵉ ligne du téléphone, l'indicateur, le bouton (ou
    // l'entrée du menu ⋯) « Enregistrer comme note… » — chacun visible, à sa taille lue
    const enteteO = (pg) => pg.evaluate(() => {
      const vu = (e) => !!e && e.checkVisibility({ visibilityProperty: true, opacityProperty: true });
      const taille = (e) => { const r = e.getBoundingClientRect(); return [Math.round(r.width), Math.round(r.height)]; };
      const ind = document.getElementById('et-ind'), enr = [...document.querySelectorAll('.et-enr')].find(vu), bt = document.querySelector('.top [data-ranger]');
      return { adresse: location.search, etiquette: vu(ind) ? ind.textContent : null, tailleEtiquette: vu(ind) ? taille(ind) : null,
        filM: vu(document.getElementById('fil-m')) ? document.getElementById('fil-m').textContent : null,
        enr: enr ? enr.dataset.enr : null, enrTexte: enr ? enr.querySelector('.et-enr-txt').innerText : null,
        bouton: vu(bt) ? { taille: taille(bt), libelle: vu(bt.querySelector('.lbl')) ? bt.querySelector('.lbl').textContent : '' } : null,
        deborde: document.documentElement.scrollWidth > innerWidth };
    });
    // la barre du haut (PC, tablette) : rien ne s'y chevauche, rien n'en sort
    const barreO = (pg) => pg.evaluate(() => {
      const els = [...document.querySelectorAll('.top > *, .top .crumbs > *')].filter((e) => !e.classList.contains('crumbs') && !e.classList.contains('spacer')
        && e.checkVisibility({ visibilityProperty: true, opacityProperty: true })).map((e) => ({ n: (e.id || e.className || e.tagName).toString().slice(0, 20), r: e.getBoundingClientRect() }));
      const f = [], top = document.querySelector('.top').getBoundingClientRect();
      for (let i = 0; i < els.length; i++) for (let j = i + 1; j < els.length; j++) {
        const a = els[i].r, c = els[j].r;
        if (a.left < c.right - 0.5 && c.left < a.right - 0.5 && a.top < c.bottom && c.top < a.bottom) f.push(`${els[i].n} / ${els[j].n}`);
      }
      els.forEach((e) => { if (e.r.right > top.right + 0.5 || e.r.left < top.left - 0.5) f.push(`${e.n} sort de la barre`); });
      return f;
    });
    const FMT_O = [['PC', 1440, 900, false], ['tablette', 820, 1180, false, true], ['téléphone', 390, 844, true]];

    // ------------------------------------------------ 1. les cartes de l'accueil : des liens, et un clic OUVRE le calcul
    // (lot S4, 10/11/2026 : l'application attrape désormais le clic pour échanger la page sans la recharger — l'ancien
    // « rien n'intercepte » est devenu faux par construction. Ce qui doit tenir, et que D1 exigeait : la carte reste un
    // lien vers la page du calcul, et un VRAI clic y mène — sans recharger le document, sans fenêtre « Nouvelle note ».
    // Une carte par format, une autre à chaque format ; les autres se vérifient par leur lien.)
    const OUVERTES = Object.entries(MODS).filter(([, m]) => !m.masque).map(([k]) => k);
    for (const [i, [fmt, w, h, tel, tactile]] of FMT_O.entries()) {
      const pg = await ctxO(w, h, tel, tactile ?? tel);
      const cle = OUVERTES[(i * 5) % OUVERTES.length];
      try {
        const navs = [];
        pg.on('request', (r) => { if (r.isNavigationRequest() && r.frame() === pg.mainFrame()) navs.push(r.url()); });
        await pg.goto(`${BASE}/`);
        await pg.waitForTimeout(300);
        const t = await pg.evaluate((mods) => {
          window.__s = Math.random();   // la sentinelle : un document rechargé la perd
          const tuiles = [...document.querySelectorAll('.tile[data-module]')];
          return { n: tuiles.length, liens: tuiles.every((x) => x.tagName === 'A' && x.getAttribute('href') === mods[x.dataset.module].page),
            attendues: Object.values(mods).filter((m) => !m.masque).length, nouvelleModule: document.querySelectorAll('[data-nouvelle-module]').length, s: window.__s };
        }, MODS);
        verif(`ouverture · accueil ${fmt} : chacune des ${t.attendues} cartes de module est un lien vers son calcul (aucun bouton « Nouvelle note » par module)`,
          t.n === t.attendues && t.liens && !t.nouvelleModule, JSON.stringify(t));
        const n0 = navs.length;
        await pg.click(`.tile[data-module="${cle}"]`);
        await pg.waitForFunction((page) => location.pathname.endsWith(`/${page}`), MODS[cle].page, { timeout: 20000 }).catch(() => {});
        const a = await pg.evaluate(() => ({ chemin: location.pathname, recherche: location.search, s: window.__s,
          fenetre: !!document.getElementById('nouvelle') && !document.getElementById('nouvelle').hidden }));
        verif(`ouverture · accueil ${fmt} : un vrai clic sur la carte « ${cle} » ouvre son calcul SANS recharger la page (aucune requête de document, la sentinelle survit), sans ?note=, sans fenêtre « Nouvelle note »`,
          a.chemin.endsWith(`/${MODS[cle].page}`) && !a.recherche && a.s === t.s && navs.length === n0 && !a.fenetre,
          JSON.stringify({ ...a, attendu: MODS[cle].page, documents: navs.slice(n0) }));
      } catch (x) { verif(`ouverture · accueil ${fmt} : le parcours va au bout`, false, String(x.message).split('\n')[0]); }
      await pg.context().close();
    }

    // ------------------------------------------------ 2. chaque module, au PC : ouvert depuis sa carte, rien n'est écrit
    {
      const pg = await ctxO(1440, 900, false);
      for (const [cle, mod] of Object.entries(MODS)) {
        const nom = `ouverture · ${cle} · PC`;
        try {
          await pg.goto(`${BASE}/`);
          let m0 = null;
          if (mod.masque) await pg.goto(`${BASE}/${mod.page}`);   // masqué : plus de carte, sa page reste servie
          else { m0 = await montage(pg); await Promise.all([pg.waitForNavigation(), pg.click(`.tile[data-module="${cle}"]`)]); }
          const ko = await pretO(pg, { apres: m0 });
          await pg.waitForTimeout(1500);   // le temps qu'une écriture de trop arrive, si elle devait arriver
          const e = await enteteO(pg), n = await notesO(pg);
          const vers = mod.vers ? MODS[mod.vers].page : mod.page;
          verif(`${nom} : ouvert${mod.masque ? ' (page d\'un module masqué)' : ' depuis sa carte'}, RIEN n'est écrit — aucune note, l'adresse sans ?note=, « Non enregistrée », « Pas encore enregistré », « Enregistrer comme note… » à sa taille`,
            !ko && n && !Object.keys(n).length && !/note=/.test(e.adresse) && new URL(pg.url()).pathname.endsWith(`/${vers}`) && e.etiquette === 'Non enregistrée'
            && e.enr === 'neuf' && e.enrTexte === 'Pas encore enregistré' && e.bouton && e.bouton.taille[1] >= 24 && e.bouton.libelle === 'Enregistrer comme note…' && !e.deborde,
            JSON.stringify({ ko, notes: n && Object.keys(n).length, ...e, url: pg.url() }));
          const f = await barreO(pg);
          verif(`${nom} : la barre du haut ne se chevauche pas (l'étiquette, l'indicateur, « Enregistrer comme note… »)`, !f.length, f.join(', '));
        } catch (x) { verif(`${nom} : le parcours va au bout`, false, String(x.message).split('\n')[0]); }
      }
      verif('ouverture · PC : aucune erreur JavaScript', !pg.erreurs.length, pg.erreurs.join(' | ').slice(0, 300));
      await pg.screenshot({ path: path.join(OUT, 'site_ouverture_pc.png') });
      await pg.context().close();
    }

    // ------------------------------------------------ 2 bis. à la tablette, le NOM de la note se lit en entier
    // (relecture du 10/11/2026 : « Enregistrer comme note… » sur toute page, ses cibles de 44 px et l'étiquette « Non
    // enregistrée » serraient le champ du nom à 110 px — « Assemblage… » — et le cachaient à la poutre en paysage, 1 px vu
    // à 1 180 px). Ce que l'œil voit : la part du champ que la barre ne coupe pas, contre la largeur du texte du nom.
    for (const [fmt, w, h] of [['tablette portrait', 820, 1180], ['tablette paysage', 1180, 820]]) {
      const pg = await ctxO(w, h, false, true);
      const coupes = [];
      for (const [cle, mod] of Object.entries(MODS)) {
        if (mod.vers) continue;
        try {
          await pg.goto(`${BASE}/${mod.page}`);
          const ko = await pretO(pg);
          const m = await pg.evaluate(() => {
            const cr = document.querySelector('.top .crumbs').getBoundingClientRect(), nom = document.getElementById('nom-note'), r = nom.getBoundingClientRect();
            const cs = getComputedStyle(nom), t = document.createElement('span');
            t.style.cssText = `position:absolute;white-space:pre;font:${cs.font}`; t.textContent = nom.value; document.body.appendChild(t);
            const texte = t.getBoundingClientRect().width; t.remove();
            const vu = Math.min(r.right, cr.right) - Math.max(r.left, cr.left);
            return { nom: nom.value, vu: Math.round(vu), texte: Math.round(texte), deborde: document.documentElement.scrollWidth > innerWidth };
          });
          // (le champ a ses marges intérieures et son cadre, 2 × 7 px : le texte tient dans la part vue moins 14 px)
          if (ko || m.deborde || m.vu < m.texte + 14) coupes.push(`${cle} : ${ko || ''}${JSON.stringify(m)}`);
        } catch (x) { coupes.push(`${cle} : ${String(x.message).split('\n')[0]}`); }
      }
      verif(`ouverture · ${fmt} (${w} px, au doigt) : à chaque module ouvert, le nom de la note se lit EN ENTIER dans la barre du haut, rien ne déborde`,
        !coupes.length, coupes.join(' | ').slice(0, 600));
      if (w === 1180) {
        await pg.goto(`${BASE}/${MODS.poutre.page}`);
        await pretO(pg);
        await pg.screenshot({ path: path.join(OUT, 'site_ouverture_nom_poutre_1180.png'), clip: { x: 0, y: 0, width: w, height: 64 } });
      }
      await pg.context().close();
    }

    // ------------------------------------------------ 3 à 5. le garde-corps aux trois formats : ranger, saisir, rouvrir
    const t0 = Date.now() - 3 * 86400000;   // une note de trois jours
    for (const [fmt, w, h, tel, tactile] of FMT_O) {
      const nom = `ouverture · garde-corps · ${fmt}`;
      const pg = await ctxO(w, h, tel, tactile ?? tel);
      try {
        await pg.goto(`${BASE}/`);
        const m0 = await montage(pg);
        await Promise.all([pg.waitForNavigation(), pg.click('.tile[data-module="garde_corps"]')]);
        verif(`${nom} : le moteur démarre`, !(await pretO(pg, { apres: m0 })));
        // « Enregistrer comme note… » : au téléphone, dans le menu ⋯
        if (tel) { await pg.click('#menu-m'); await pg.waitForTimeout(150); }
        const sel = tel ? '#mmenu [data-ranger]' : '.top [data-ranger]';
        const bt = await pg.evaluate((s) => { const e = document.querySelector(s); const r = e.getBoundingClientRect();
          return { vu: e.checkVisibility({ visibilityProperty: true, opacityProperty: true }), l: Math.round(r.width), h: Math.round(r.height), texte: e.innerText.trim() }; }, sel);
        verif(`${nom} : « Enregistrer comme note… » ${tel ? 'dans le menu ⋯' : 'dans la barre du haut'}, visible, à sa taille`,
          bt.vu && bt.h >= (tactile ?? tel ? 44 : 24) && bt.l >= bt.h && (tel || fmt === 'tablette' || bt.texte === 'Enregistrer comme note…') && (!tel || bt.texte === 'Enregistrer comme note…'), JSON.stringify(bt));
        await pg.click(sel);
        await pg.waitForTimeout(150);
        const fen = await pg.evaluate(() => { const c = document.querySelector('#et-rangement .et-rg-carte'), r = c.getBoundingClientRect();
          const champs = [...document.querySelectorAll('#et-rangement input, #et-rangement button')].filter((x) => x.checkVisibility()).map((x) => Math.round(x.getBoundingClientRect().height));
          return { vu: c.checkVisibility({ visibilityProperty: true, opacityProperty: true }), dedans: r.left >= 0 && r.top >= 0 && r.right <= innerWidth && r.bottom <= innerHeight,
            focus: document.activeElement && document.activeElement.id, titre: document.getElementById('et-rg-titre').textContent, hMin: Math.min(...champs) }; });
        verif(`${nom} : la fenêtre « Enregistrer comme note » s'ouvre dans l'écran, le nom choisi, ses cibles à la taille du ${tactile ?? tel ? 'doigt (44 px)' : 'pointeur'}`,
          fen.vu && fen.dedans && fen.focus === 'et-rg-nom' && fen.titre === 'Enregistrer comme note' && fen.hMin >= (tactile ?? tel ? 44 : 28), JSON.stringify(fen));
        await pg.fill('#et-rg-nom', `Garde-corps rangé · ${fmt}`);
        await pg.fill('#et-rg-chantier', 'Essai ouverture');
        await pg.click('#et-rangement button[type="submit"]');
        await pg.waitForTimeout(250);
        let n = await notesO(pg), e = await enteteO(pg);
        const id = new URLSearchParams(e.adresse).get('note');
        verif(`${nom} : « Enregistrer » écrit UNE note, nommée et rangée ; l'adresse prend ?note= ; l'en-tête dit « Indice A »`,
          Object.keys(n).length === 1 && n[id] && n[id].nom === `Garde-corps rangé · ${fmt}` && n[id].chantier === 'Essai ouverture'
          && (tel ? e.filM && e.filM.startsWith('Indice A · Essai ouverture') : e.etiquette === 'Indice A') && e.enr === 'ok',
          JSON.stringify({ notes: Object.keys(n), ...e }));
        if (tel) { await pg.click('.mtabs [data-onglet="donnees"]'); await pg.waitForTimeout(150); }
        await pg.screenshot({ path: path.join(OUT, `site_ouverture_rangee_${tel ? 'tel' : fmt === 'PC' ? 'pc' : 'tablette'}.png`) });
        // une saisie (H = 1 300 mm) : la note change, sa date avance
        const avant = n[id].modifie;
        await pg.fill('input[data-chemin="geometrie/H"]', '1300');
        await pg.press('input[data-chemin="geometrie/H"]', 'Enter');
        await pretO(pg);
        n = await notesO(pg);
        verif(`${nom} : une saisie modifie la note (H = 1 300 mm) et avance sa date`, Object.keys(n).length === 1 && n[id].modifie > avant
          && JSON.stringify(n[id].etat).includes('1300'), JSON.stringify({ avant, apres: n[id].modifie }));
        // rouvrir sans modifier : la note « de trois jours », d'indice C ; sa date ne bouge pas
        await pg.evaluate(([i, t]) => { const ns = JSON.parse(localStorage.getItem('stab.notes.v1')); ns[i].modifie = t; ns[i].indice = 'C'; localStorage.setItem('stab.notes.v1', JSON.stringify(ns)); }, [id, t0]);
        await pg.reload();
        verif(`${nom} : rouverte, le moteur démarre`, !(await pretO(pg)));
        await pg.waitForTimeout(1500);
        n = await notesO(pg); e = await enteteO(pg);
        verif(`${nom} : ROUVRIR la note sans la modifier ne change pas sa date (il y a trois jours) ; la même note, la même hauteur ; l'en-tête dit son indice réel « Indice C »`,
          Object.keys(n).length === 1 && n[id].modifie === t0 && (await pg.inputValue('input[data-chemin="geometrie/H"]')).replace(/\s/g, '') === '1300'
          && (tel ? e.filM && e.filM.startsWith('Indice C · ') : e.etiquette === 'Indice C'), JSON.stringify({ modifie: n[id].modifie, t0, ...e }));
        // ouvrir un autre élément n'est pas une modification ; une saisie, si
        await pg.fill('input[data-chemin="geometrie/H"]', '1250');
        await pg.press('input[data-chemin="geometrie/H"]', 'Enter');
        await pretO(pg);
        n = await notesO(pg);
        verif(`${nom} : la première modification de la note rouverte la date (aujourd'hui)`, n[id].modifie > Date.now() - 600000, JSON.stringify({ modifie: n[id].modifie }));
        await pg.screenshot({ path: path.join(OUT, `site_ouverture_indice_${tel ? 'tel' : fmt === 'PC' ? 'pc' : 'tablette'}.png`) });
        verif(`${nom} : aucune erreur JavaScript`, !pg.erreurs.length, pg.erreurs.join(' | ').slice(0, 300));
      } catch (x) { verif(`${nom} : le parcours va au bout`, false, String(x.message).split('\n')[0]); }
      await pg.context().close();
    }

    // ------------------------------------------------ 6. un lien vers une note absente ; une note d'un autre module
    for (const [fmt, w, h, tel, tactile] of FMT_O) {
      const nom = `ouverture · note absente · ${fmt}`;
      const pg = await ctxO(w, h, tel, tactile ?? tel);
      try {
        await pg.goto(`${BASE}/${MODS.plancher.page}?note=nulle-part`);
        verif(`${nom} : le moteur démarre`, !(await pretO(pg)));
        await pg.waitForTimeout(1500);
        const a = await pg.evaluate(() => {
          const al = document.getElementById('et-alerte'), imp = al.querySelector('.et-alerte-importer'), vu = (e) => !!e && e.checkVisibility({ visibilityProperty: true, opacityProperty: true });
          const r = al.getBoundingClientRect(), ri = vu(imp) ? imp.getBoundingClientRect() : null;
          const x = ri && document.elementFromPoint(ri.left + ri.width / 2, ri.top + ri.height / 2);
          return { vu: vu(al), texte: al.querySelector('.et-alerte-txt').textContent, dedans: r.left >= 0 && r.top >= 0 && r.right <= innerWidth && r.bottom <= innerHeight,
            importer: ri ? { l: Math.round(ri.width), h: Math.round(ri.height), atteint: !!x && imp.contains(x), texte: imp.textContent.trim() } : null,
            exporter: vu(al.querySelector('.et-alerte-stab')), adresse: location.search };
        });
        const n = await notesO(pg), e = await enteteO(pg);
        verif(`${nom} : le message dit que la note n'est pas dans ce navigateur, dans l'écran, avec « Importer .stab » atteint (${tactile ?? tel ? '44' : '24'} px) ; RIEN n'est créé`,
          a.vu && /n'est pas dans ce navigateur/.test(a.texte) && a.dedans && a.importer && a.importer.atteint && a.importer.texte === 'Importer .stab'
          && a.importer.h >= (tactile ?? tel ? 44 : 24) && !a.exporter && n && !Object.keys(n).length && e.enr === 'neuf', JSON.stringify({ ...a, notes: n && Object.keys(n).length, enr: e.enr }));
        await pg.screenshot({ path: path.join(OUT, `site_ouverture_absente_${tel ? 'tel' : fmt === 'PC' ? 'pc' : 'tablette'}.png`) });
        // « Importer .stab » ouvre le choix du fichier ; le fichier choisi s'ouvre par la page de SON module
        const fichier = path.join(OUT, 'ouverture_importee.stab');
        fs.writeFileSync(fichier, JSON.stringify({ format: 'stab', version: 1, note: { module: 'garde_corps', nom: 'Note importée', chantier: 'Essai ouverture', indice: 'B', etat: null } }));
        const [choix] = await Promise.all([pg.waitForEvent('filechooser', { timeout: 10000 }), pg.click('#et-alerte .et-alerte-importer')]);
        const m0 = await montage(pg);
        await Promise.all([pg.waitForNavigation(), choix.setFiles(fichier)]);
        verif(`${nom} : « Importer .stab » ouvre le fichier choisi, par la page de son module`, !(await pretO(pg, { apres: m0 })) && new URL(pg.url()).pathname.endsWith(`/${MODS.garde_corps.page}`)
          && (await pg.inputValue('#nom-note')) === 'Note importée', pg.url());
        // une note d'un AUTRE module, demandée à la page du plancher : elle s'ouvre par la page de son module
        const idG = new URLSearchParams(new URL(pg.url()).search).get('note');
        await pg.goto(`${BASE}/${MODS.plancher.page}?note=${idG}`);
        await pretO(pg);
        verif(`${nom} : une note d'un autre module (garde-corps), demandée à la page du plancher, s'ouvre par la page de son module`,
          new URL(pg.url()).pathname.endsWith(`/${MODS.garde_corps.page}`) && new URL(pg.url()).searchParams.get('note') === idG
          && Object.keys(await notesO(pg)).length === 1, pg.url());
        verif(`${nom} : aucune erreur JavaScript`, !pg.erreurs.length, pg.erreurs.join(' | ').slice(0, 300));
      } catch (x) { verif(`${nom} : le parcours va au bout`, false, String(x.message).split('\n')[0]); }
      await pg.context().close();
    }
  }

  // ---------------------------------------------------------------- l'établi compact (pilote « Poutres béton armé »)
  // Trois colonnes : les DONNÉES (colonne compacte, 09/11/2026 : la LIGNE de la poutre ouverte dans l'en-tête du panneau —
  // son nom qu'un clic modifie, la liste des poutres, copier, supprimer — puis ses rubriques en accordéon), le DESSIN, les
  // RÉSULTATS. La carte de l'accueil ouvre le calcul lui-même ; RIEN n'est écrit tant qu'on ne modifie rien ; une seule
  // rubrique ouverte à la fois et chaque champ s'atteint (R1 : rien d'inatteignable) ; un clic sur une pièce du dessin ouvre SA ligne dans les
  // données (un glisser, non), et une ligne choisie éclaire sa pièce ; la sélection survit au calcul ; « Annuler » et
  // « Rétablir » ; chaque vérification (deux lignes) ouvre SA fenêtre de détail ; une note sans effort dit « Données
  // incomplètes », jamais « Conforme » ; la note PDF se fait dans le navigateur ; le .stab garde son nom (pas de .json) ;
  // un enregistrement Streamlit s'ouvre ; « Enregistrer comme note… » nomme, range et écrit ; les colonnes se replient et
  // se redimensionnent.
  //   filtre « pilote »
  if (!FILTRE || FILTRE === 'pilote') {
    const fs = require('fs');
    const c = await b.newContext({ viewport: { width: 1440, height: 900 }, acceptDownloads: true });
    const g = await c.newPage();
    g.erreurs = [];
    g.on('pageerror', (e) => g.erreurs.push(e.message));
    g.on('console', (m) => { if (m.type() === 'error') g.erreurs.push(m.text().slice(0, 300)); });
    const nNotes = () => g.evaluate(() => { try { return Object.keys(JSON.parse(localStorage.getItem('stab.notes.v1') || '{}')).length; } catch (e) { return -1; } });
    const tranquille = () => g.waitForFunction(() => !document.querySelector('.calcule.on'), null, { timeout: 60000 });
    const lireEtat = () => g.evaluate(() => {
      const vu = (e) => !!e && e.checkVisibility({ visibilityProperty: true, opacityProperty: true });
      return { url: location.search,
        ouvertes: [...document.querySelectorAll('#donnees .et-arbre .sec[data-sec].open')].map((x) => x.dataset.sec),
        cibles: [...document.querySelectorAll('#donnees .et-cible[data-cible]')].filter(vu).map((x) => x.dataset.cible),
        surlignees: [...new Set([...document.querySelectorAll('#stage .view.on [data-sel].et-sel')].map((x) => x.dataset.sel))],
        enr: (document.querySelector('.top .et-enr') || {}).dataset?.enr, statut: document.getElementById('statut').textContent.trim() };
    });
    // ouvrir une rubrique si elle est fermée (un clic sur l'en-tête d'une rubrique ouverte la refermerait)
    const ouvrirRub = async (k) => {
      if (!(await g.$eval(`#donnees .sec[data-sec="${k}"]`, (x) => x.classList.contains('open')))) await g.click(`#donnees .sec[data-sec="${k}"] > .sechd`);
      await g.waitForTimeout(80);
    };
    // la LIGNE de la poutre ouverte (en-tête du panneau de gauche) : son nom, le nombre de poutres, le compte sur le bouton
    // de la liste, supprimer allumé ou éteint, le titre des résultats ; la liste (les noms, l'ouverte cochée d'une étoile)
    const LIGNE = '.panel.left .phead .et-elt .et-elsel', NOM = `${LIGNE} input.et-elt-nom`;
    const etatLigne = () => g.evaluate((s) => { const l = document.querySelector(s);
      return { nom: l.querySelector('input.et-elt-nom').value, n: l.dataset.elements, compte: (l.querySelector('.et-elt-liste .et-mn-b .n') || {}).textContent || '',
        supprimer: !l.querySelector('[data-supprimer]').disabled, rp: document.querySelector('#resultat .et-rp b').textContent }; }, LIGNE);
    const liste = () => g.$$eval(`${LIGNE} .et-elt-liste .et-mn-l [data-activer]`,
      (x) => x.map((b) => b.querySelector('.nom').textContent + (b.classList.contains('on') && b.getAttribute('aria-checked') === 'true' ? '*' : '')).join());
    try {
      await ouvrir(g, `${BASE}/index.html`);
      let m0 = await montage(g);
      await Promise.all([g.waitForNavigation(), g.click('.tile[data-module="poutre"]')]);
      await pretEcran(g, { apres: m0 });
      let e = await lireEtat();
      verif('pilote : la carte de l\'accueil ouvre le calcul lui-même (sans fenêtre « Nouvelle note »), une poutre',
        /poutre(\.html)?$/.test(new URL(g.url()).pathname) && !e.url && (await g.$eval(LIGNE, (x) => x.dataset.elements)) === '1', `${g.url()} · ${e.url}`);
      verif('pilote : l\'ouvrir pour regarder n\'écrit rien (aucune note), l\'indicateur dit « Pas encore enregistré »',
        (await nNotes()) === 0 && e.enr === 'neuf', JSON.stringify({ notes: await nNotes(), enr: e.enr }));
      // (deuxième passe) l'état d'une section est l'en-tête de son bloc ; la pastille de la NOTE ne s'affiche que dès deux
      // poutres (seule, chaque section dit le sien)
      const etatBloc = await g.$eval('#resultat .et-bloc .et-bloc-h .e', (x) => x.textContent);
      verif('pilote : une note sans effort dit « Données incomplètes », jamais « Conforme »',
        etatBloc === 'Données incomplètes' && !e.statut.includes('Conforme') && (await g.$eval('#resultat .et-bloc', (x) => x.classList.contains('inc'))), `${etatBloc} · ${e.statut}`);
      verif('pilote : une seule rubrique ouverte par défaut, « Caractéristiques » (lot 4 : le titre des dalles)', e.ouvertes.join() === 'pt', JSON.stringify(e.ouvertes));
      // (colonne de gauche compacte, 09/11/2026) plus d'arborescence : la LIGNE de la poutre ouverte est dans l'EN-TÊTE du
      // panneau, à côté d'« Annuler » et « Rétablir » — son NOM en champ (le seul champ « nom » de la page : ni dans les
      // données, ni dans les résultats, qui le LISENT), la liste des poutres (« V1 · 20 × 40 cm », cochée ; « Ajouter une
      // poutre »), copier, supprimer (éteint : elle est seule), sans taux ni pastille
      const ligne = await g.evaluate(() => {
        const ph = document.querySelector('.panel.left .phead'), l = ph.querySelector(':scope > .et-elt > .et-elsel'), n = l && l.querySelector('input.et-elt-nom');
        const on = l && l.querySelector('.et-elt-liste .et-mn-l .et-elt-i.on');
        return { ordre: [...ph.children].map((x) => (x.classList.contains('et-elt') ? 'elt' : x.dataset.historique || (x.dataset.coll ? 'replier' : x.id || x.className))).join(),
          nom: n ? n.value : null, champ: !!n && n.dataset.chemin === 'nom' && n.dataset.sorte === 'texte', nomsPage: document.querySelectorAll('[data-chemin="nom"]').length,
          liste: on ? `${on.querySelector('.nom').textContent} ${on.querySelector('.dim').textContent}`.replace(/\s+/g, ' ').trim() : null, coche: !!on && on.getAttribute('aria-checked') === 'true',
          ajouter: ((l && l.querySelector('.et-elt-liste .et-mn-l [data-ajouter]')) || {}).textContent?.trim(), compte: !!l && !!l.querySelector('.et-elt-liste .et-mn-b .n'),
          copier: !!l && !!l.querySelector('button.et-elt-b[data-dupliquer-index="0"]'),
          supprimerEteint: !!l && !!l.querySelector('button.et-elt-b.danger[data-supprimer="0"][data-confirmer]:disabled'),
          pastille: !!l && !!l.querySelector('.chip, .pct, .status') };
      });
      verif('pilote : la LIGNE de la poutre ouverte est dans l\'en-tête du panneau (avant Annuler, Rétablir) — le nom « V1 » en champ (le seul de la page), la liste « V1 · 20 × 40 cm » cochée et « Ajouter une poutre », copier, supprimer éteint (seule), sans taux ni pastille',
        ligne.ordre === 'elt,calcule,annuler,retablir,replier' && ligne.nom === 'V1' && ligne.champ && ligne.nomsPage === 1 && ligne.liste === 'V1 · 20 × 40 cm' && ligne.coche
        && ligne.ajouter === 'Ajouter une poutre' && !ligne.compte && ligne.copier && ligne.supprimerEteint && !ligne.pastille, JSON.stringify(ligne));
      // le contrat du DOM : les données commencent par les rubriques de la poutre ; plus rien de l'arborescence, du sélecteur
      // en segments, du nom en champ dans les résultats (leur tête le lit : « V1 », puis les dimensions)
      const contrat = await g.evaluate(() => {
        const don = document.getElementById('donnees'), a = don.firstElementChild, rp = document.querySelector('#resultat .et-rp');
        return { premier: !!a && a.matches('.et-arbre.et-arbre-c[data-poutre="0"]') && !!a.firstElementChild && a.firstElementChild.matches('.sec[data-sec]'),
          anciens: ['.et-pt', '.et-pt-l', '.et-pt-nom', '.et-pt-add', '.et-arbre-h', '.et-elsel .seg', '.et-elsel.seul', '.et-arbre-c.et-seul', '.et-rp-nom', '.et-rp-c',
            '#donnees .et-elsel', '[data-renommer]'].filter((s) => document.querySelector(s)),
          rp: rp ? [...rp.children].map((x) => `${x.tagName}:${x.textContent.trim()}`).join(' | ') : null };
      });
      verif('pilote : les données commencent par les rubriques (ni arborescence, ni sélecteur en segments, ni « Renommer ») ; la tête des résultats lit le nom (plus de champ)',
        contrat.premier && !contrat.anciens.length && /^B:V1 \| SPAN:20 × 40 cm · /.test(contrat.rp || ''), JSON.stringify(contrat));
      const lg0 = await ligneElement(g);
      verif('pilote · PC 1440 : la ligne de la poutre tient dans l\'en-tête (une rangée, rien ne déborde ni ne se chevauche, le nom entier)', lg0 && !lg0.fautes.length && lg0.nomEntier, JSON.stringify(lg0));
      // l'accordéon : un en-tête ouvre SA rubrique et referme les autres — UNE seule ouverte à la fois (UI1, décision du
      // propriétaire du 13/11/2026 ; le harnais suit : avant, les autres restaient ouvertes) — et la referme ;
      // chaque champ s'atteint (une pièce choisie montre son détail) — le nom aussi, dans la ligne de la poutre
      const cles = await g.$$eval('#donnees .et-arbre .sec[data-sec]', (x) => x.map((y) => y.dataset.sec));
      const CHAMPS = '#donnees [data-chemin], .panel.left .phead [data-chemin]';
      const champs = await g.$$eval(CHAMPS, (x) => [...new Set(x.map((y) => y.dataset.chemin))]);
      const vus = new Set();
      const accordeon = [];
      const noterVus = async () => (await g.$$eval(CHAMPS, (x) => x.filter((y) => y.checkVisibility()).map((y) => y.dataset.chemin))).forEach((x) => vus.add(x));
      for (const k of cles) {
        if (!(await g.$eval(`#donnees .sec[data-sec="${k}"]`, (x) => x.classList.contains('open')))) await g.click(`#donnees .sec[data-sec="${k}"] > .sechd`);
        await g.waitForTimeout(100);
        e = await lireEtat();
        if (e.ouvertes.join() !== k) accordeon.push(`${k}: ${e.ouvertes.join()}`);
        await noterVus();
        const pieces = await g.$$eval(`#donnees .sec[data-sec="${k}"] .et-piece [data-deplier].et-dep`, (x) => x.length);
        for (let i = 0; i < pieces; i++) {
          await g.click(`#donnees .sec[data-sec="${k}"] .et-piece:has(.et-dep) >> nth=${i} >> .et-dep`);
          await g.waitForTimeout(60);
          await noterVus();
        }
        // les actions rangées dans un menu ⋯ (copier, supprimer une section) s'atteignent en l'ouvrant
        const menus = await g.$$eval(`#donnees .sec[data-sec="${k}"] [data-menu]`, (x) => x.length);
        for (let i = 0; i < menus; i++) {
          await g.click(`#donnees .sec[data-sec="${k}"] [data-menu] >> nth=${i}`);
          await g.waitForTimeout(60);
          await noterVus();
          await g.keyboard.press('Escape');
        }
      }
      verif(`pilote : accordéon — chaque en-tête (${cles.join(', ')}) ouvre SA rubrique et referme les autres (une seule ouverte à la fois)`, cles.length === 4 && !accordeon.length, accordeon.join(' | '));
      const caches = champs.filter((x) => !vus.has(x));
      verif(`pilote : chacun des ${champs.length} champs des données s'atteint (rubrique ouverte, pièce dépliée ; le nom dans la ligne de la poutre)`, !caches.length && champs.includes('nom'), caches.join(', '));
      await g.screenshot({ path: path.join(OUT, 'site_pilote_rubriques.png') });
      await g.click(`#donnees .sec[data-sec="${cles[cles.length - 1]}"] > .sechd`);
      await g.waitForTimeout(100);
      verif('pilote : un clic sur l\'en-tête de la rubrique ouverte la referme (les quatre fermées)', !(await lireEtat()).ouvertes.length, JSON.stringify((await lireEtat()).ouvertes));
      // le dessin : un clic sur le béton ouvre « Caractéristiques » (lot 4 : le titre des dalles) ; un GLISSER ne choisit rien ;
      // un clic sur un lit l'ouvre dans « Armatures »
      await g.keyboard.press('Escape');
      const centre = async (sel) => g.$eval(`#stage .view.on ${sel}`, (x) => { const q = x.getBoundingClientRect(); return { x: q.left + q.width / 2, y: q.top + q.height / 2 }; });
      const pt0 = await centre('[data-sel="s0.beton"] rect');
      await g.mouse.click(pt0.x, pt0.y);
      await g.waitForTimeout(150);
      await g.keyboard.press('Escape');
      const pt = await centre('[data-sel="s0.beton"] rect');
      await g.mouse.move(pt.x, pt.y);
      await g.mouse.down();
      await g.mouse.move(pt.x + 60, pt.y + 30, { steps: 6 });
      await g.mouse.up();
      e = await lireEtat();
      verif('pilote : glisser sur le dessin (déplacer la vue) ne choisit rien', !e.surlignees.length && e.ouvertes.join() === 'pt', JSON.stringify(e));
      await g.click('#zoom [data-zoom="ajuster"]');
      await g.waitForTimeout(150);
      const an = await centre('[data-sel="s0.lit-inf-0"] text.an');
      await g.mouse.click(an.x, an.y);
      await g.waitForTimeout(250);
      e = await lireEtat();
      verif('pilote : un clic sur l\'étiquette « L1 » du dessin ouvre « Armatures », éclaire la ligne du lit et ses barres',
        e.ouvertes.join() === 'arm' && e.cibles.join() === 's0.lit-inf-0' && e.surlignees.join() === 's0.lit-inf-0', JSON.stringify(e));
      await g.screenshot({ path: path.join(OUT, 'site_pilote_clic_dessin.png') });
      // (lot 4, E15 — le propriétaire : « toucher une barre ouvre sa rubrique Armatures », comme les dalles) : une BARRE du
      // lit supérieur, touchée sur le dessin, ouvre « Armatures » et déplie la ligne de SON lit
      const bs = await centre('.pc.lit[data-sel="s0.lit-sup-0"] > circle');
      await g.mouse.click(bs.x, bs.y);
      await g.waitForTimeout(250);
      e = await lireEtat();
      verif('pilote : toucher une BARRE du dessin (lit supérieur) ouvre « Armatures » et déplie la ligne de son lit (lot 4)',
        e.ouvertes.join() === 'arm' && e.cibles.join() === 's0.lit-sup-0' && e.surlignees.join() === 's0.lit-sup-0', JSON.stringify(e));
      // le dessin amène à une rubrique : elle s'ouvre et TOUTES les autres se referment, même ouvertes à la main (UI1 — avant,
      // une rubrique ouverte à la main restait ouverte : le harnais suit la décision du 13/11/2026)
      await g.click('#donnees .sec[data-sec="so"] > .sechd');
      const pb = await centre('[data-sel="s0.beton"] rect');
      await g.mouse.click(pb.x, pb.y);
      await g.waitForTimeout(200);
      e = await lireEtat();
      verif('pilote : le béton cliqué ouvre « Caractéristiques » et referme les autres, « Sections » aussi (ouverte à la main) — une seule ouverte',
        e.ouvertes.join() === 'pt' && e.surlignees.join() === 's0.beton', JSON.stringify(e));
      const an2 = await centre('[data-sel="s0.lit-inf-0"] text.an');
      await g.mouse.click(an2.x, an2.y);
      await g.waitForTimeout(200);
      // une ligne des données éclaire sa pièce sur le dessin (l'étiquette C1 de la ligne la choisit et la déplie)
      await g.click('#donnees [data-cible="s0.cadre-0"] .et-tag');
      await g.waitForTimeout(100);
      e = await lireEtat();
      verif('pilote : choisir le cadre C1 dans les données l\'éclaire sur le dessin, et montre ses poignées (cachées sinon)', e.surlignees.join() === 's0.cadre-0' && e.cibles.join() === 's0.cadre-0'
        && await g.evaluate(() => [...document.querySelectorAll('#stage .view.on .pc.cadre .poignee')].every((x) => x.checkVisibility({ visibilityProperty: true }) === !!x.closest('.et-sel'))
          && !!document.querySelector('#stage .view.on .pc.cadre.et-sel .poignee')), JSON.stringify(e));
      // la première saisie écrit la note ; la sélection survit au calcul
      await g.fill('#donnees input[data-chemin="sections/0/inf/0/n"]', '3');
      await g.press('#donnees input[data-chemin="sections/0/inf/0/n"]', 'Enter');
      await tranquille();
      await g.waitForTimeout(200);
      e = await lireEtat();
      verif('pilote : la PREMIÈRE saisie écrit la note (une seule), l\'adresse la nomme, l\'indicateur dit « Enregistré »',
        (await nNotes()) === 1 && /^\?note=/.test(e.url) && e.enr === 'ok', JSON.stringify({ notes: await nNotes(), url: e.url, enr: e.enr }));
      verif('pilote : la rubrique ouverte et la sélection survivent au calcul', e.ouvertes.join() === 'arm' && e.surlignees.length === 1, JSON.stringify(e));
      // annuler, rétablir (boutons et clavier)
      const nLit = () => g.inputValue('#donnees input[data-chemin="sections/0/inf/0/n"]');
      await g.click('[data-historique="annuler"]');
      await tranquille();
      await g.waitForTimeout(150);
      const apresAnnuler = await nLit();
      await g.click('[data-historique="retablir"]');
      await tranquille();
      await g.waitForTimeout(150);
      const apresRetablir = await nLit();
      await g.click('#stage');
      await g.keyboard.press('Control+z');
      await tranquille();
      await g.waitForTimeout(150);
      const apresCtrlZ = await nLit();
      verif('pilote : « Annuler » rend 2 barres, « Rétablir » 3, Ctrl+Z annule encore', apresAnnuler === '2' && apresRetablir === '3' && apresCtrlZ === '2',
        JSON.stringify({ apresAnnuler, apresRetablir, apresCtrlZ }));
      // des efforts : un taux ; chaque vérification sur deux lignes ouvre SA fenêtre de détail
      await g.click('#donnees .sec[data-sec="so"] > .sechd');
      for (const [ch, v] of [['sections/0/M_inf', '60'], ['sections/0/V', '40']]) {
        await g.fill(`#donnees input[data-chemin="${ch}"]`, v);
        await g.press(`#donnees input[data-chemin="${ch}"]`, 'Enter');
        await tranquille();
      }
      await g.waitForTimeout(200);
      // DEUX lignes : la 1ʳᵉ (nom, pièce, taux) et la 2ᵉ (la comparaison) ne passent jamais à la ligne
      const lignes = await g.$$eval('#resultat .el.vc[data-calcul]', (x) => x.map((y) => {
        const h = (s) => Math.round(y.querySelector(s).getBoundingClientRect().height);
        return { k: y.dataset.calcul, l1: h('.l1'), l2: h('.l2'), n: y.children.length };
      }));
      verif('pilote : avec des efforts, l\'état n\'est plus « Données incomplètes » ; cinq vérifications à taux', !(await g.textContent('#resultat .et-bloc .et-bloc-h')).includes('incomplètes') && lignes.length === 5, JSON.stringify(lignes));
      verif('pilote : chaque vérification tient sur deux lignes (aucune ne passe à la ligne)', lignes.every((l) => l.n === 2 && l.l1 <= 26 && l.l2 <= 20), JSON.stringify(lignes));
      const fen = [];
      for (const l of lignes) {
        await g.click(`#resultat .el.vc[data-calcul="${l.k}"]`);
        await g.waitForTimeout(80);
        if (!(await g.isVisible(`#ck-${l.k}`))) fen.push(l.k);
        await g.keyboard.press('Escape');
      }
      verif('pilote : chaque ligne du résultat ouvre SA fenêtre de détail (formules, critère, référence)', !fen.length && (await g.$$eval('#volets .ck-crit', (x) => x.length)) >= lignes.length, fen.join(', '));
      await g.click('#resultat .el.vc[data-calcul="s0-inf"]');
      await g.screenshot({ path: path.join(OUT, 'site_pilote_detail.png') });
      await g.keyboard.press('Escape');
      // ---- (deuxième passe) l'en-tête technique du dessin ; le zoom discret
      const ent = await g.evaluate(() => { const x = document.querySelector('#stage .view.on .et-ent'); return x ? { t: x.textContent.replace(/\s+/g, ' ').trim(), eff: x.querySelectorAll('.et-eff > span').length } : null; });
      // (lot 4, E15 — comme les dalles, DAL5a : la ligne des lits « Inf. 2Ø16 · Sup. 2Ø16 » répétait ce que le dessin nomme,
      //  « L1 : 2Ø16 » ; elle est retirée, celle des étriers reste — le dessin ne dit ni leur Ø ni leur pas ; le harnais suit)
      verif('pilote : l\'en-tête du dessin nomme la section, ses matériaux et ses étriers, et la bande des trois efforts — plus les lits, que le dessin nomme',
        ent && /^SECTION A\s*· 20 × 40 cm · C30\/37 · B500\s*1 cadre Ø10 · e = 30 cm/.test(ent.t) && !/Inf\. 2Ø16|Sup\. 2Ø16/.test(ent.t) && ent.eff === 3, JSON.stringify(ent));
      await g.mouse.move(5, 450);
      await g.waitForTimeout(300);
      const zLoin = await g.$eval('#zoom', (x) => +getComputedStyle(x).opacity);
      const zc = await g.$eval('.canvas .stage', (x) => { const q = x.getBoundingClientRect(); return { x: q.left + q.width / 2, y: q.top + 40 }; });
      await g.mouse.move(zc.x, zc.y);
      await g.waitForTimeout(300);
      const zPres = await g.$eval('#zoom', (x) => +getComputedStyle(x).opacity);
      verif('pilote : le zoom est discret — invisible loin de la toile, visible au survol ; « ajuster » est une icône (aucun « 100 % » affiché)',
        zLoin === 0 && zPres === 1 && !(await g.$eval('#zoom .zpct', (x) => x.innerText.trim())), JSON.stringify({ zLoin, zPres }));
      // ---- une deuxième section : celle qu'on choisit à gauche est celle du dessin et des résultats
      await g.click('#donnees .sec[data-sec="so"] .et-pied .et-add');
      await tranquille();
      await g.waitForTimeout(200);
      const sync = () => g.evaluate(() => ({ vue: document.querySelector('#vues .on')?.dataset.vue,
        blocs: [...document.querySelectorAll('#resultat .et-bloc')].filter((b) => !b.hidden).map((b) => b.dataset.section),
        arm: document.querySelector('#donnees .et-arm.on')?.dataset.section }));
      let sy = await sync();
      verif('pilote : deux sections — le dessin et les résultats montrent la section courante seule', sy.vue === `s${sy.arm}` && sy.blocs.join() === sy.arm, JSON.stringify(sy));
      await ouvrirRub('arm');
      await g.click('#donnees .et-secsel [data-section-courante="1"]');
      await g.waitForTimeout(200);
      sy = await sync();
      verif('pilote : la section B choisie à gauche : le dessin montre B, les résultats le bloc de B seul', sy.vue === 's1' && sy.blocs.join() === '1' && sy.arm === '1', JSON.stringify(sy));
      await g.click('#vues [data-vue="toutes"]');
      await g.waitForTimeout(200);
      sy = await sync();
      verif('pilote : la vue « Toutes » montre les blocs de toutes les sections', sy.vue === 'toutes' && sy.blocs.join() === '0,1', JSON.stringify(sy));
      await g.screenshot({ path: path.join(OUT, 'site_pilote_toutes.png') });
      await g.click('#donnees .et-secsel [data-section-courante="0"]');
      await g.waitForTimeout(200);
      // ---- les barres qu'un cadre entoure : au dessin (sa poignée s'aimante aux barres), dans les données (un clic par bout)
      await g.fill('#donnees input[data-chemin="sections/0/inf/0/n"]', '4');
      await g.press('#donnees input[data-chemin="sections/0/inf/0/n"]', 'Enter');
      await tranquille();
      await g.click('#donnees .et-arm.on .et-pied .et-add[data-valeur="etrier"]');
      await tranquille();
      await g.waitForTimeout(200);
      const etriers = () => g.evaluate(() => { const id = new URLSearchParams(location.search).get('note'); return JSON.parse(localStorage.getItem('stab.notes.v1'))[id].etat.poutres[0].sections[0].etriers; });
      verif('pilote : « + Cadre » pose un 2ᵉ cadre à l\'intérieur du premier (barres 2 à 3 sur 4)', JSON.stringify((await etriers())[1]) === '{"type":"etrier","d":10,"de":2,"a":3}', JSON.stringify(await etriers()));
      const lab = await g.evaluate(() => { const t = [...document.querySelectorAll('#stage .view.on .pc.cadre text.an')].find((x) => x.textContent === 'C2'); const q = t.getBoundingClientRect(); return { x: q.left + q.width / 2, y: q.top + q.height / 2 }; });
      await g.mouse.click(lab.x, lab.y);
      await g.waitForTimeout(200);
      const hA = await g.$eval('#stage .view.on .pc.cadre.et-sel .poignee[data-bout="a"] .o', (x) => { const q = x.getBoundingClientRect(); return { x: q.left + q.width / 2, y: q.top + q.height / 2 }; });
      const b4 = await g.evaluate(() => { const c = [...document.querySelectorAll('#stage .view.on .pc.lit[data-sel="s0.lit-inf-0"] > circle')].pop(); const q = c.getBoundingClientRect(); return { x: q.left + q.width / 2 }; });
      await g.mouse.move(hA.x, hA.y);
      await g.mouse.down();
      await g.mouse.move(hA.x + (b4.x - hA.x) / 2, hA.y, { steps: 4 });
      await g.mouse.move(b4.x, hA.y, { steps: 4 });
      await g.mouse.up();
      await tranquille();
      await g.waitForTimeout(200);
      verif('pilote : la poignée droite de C2, glissée jusqu\'à la barre 4, s\'y aimante (barres 2 à 4)', JSON.stringify((await etriers())[1]) === '{"type":"etrier","d":10,"de":2,"a":4}', JSON.stringify(await etriers()));
      await g.screenshot({ path: path.join(OUT, 'site_pilote_cadre.png') });
      await g.click('#donnees [data-cible="s0.cadre-1"] .et-barres [data-barre="1"]');
      await tranquille();
      await g.waitForTimeout(150);
      const plage1 = JSON.stringify((await etriers())[1]);
      await g.click('#donnees [data-cible="s0.cadre-1"] .et-barres [data-barre="1"]');
      await tranquille();
      await g.waitForTimeout(150);
      verif('pilote : dans les données, la barre 1 élargit C2 à toute la largeur ; cliquée de nouveau (un bout), elle en sort',
        plage1 === '{"type":"etrier","d":10}' && JSON.stringify((await etriers())[1]) === '{"type":"etrier","d":10,"de":2,"a":4}', `${plage1} → ${JSON.stringify((await etriers())[1])}`);
      // ---- la liste de contrôle : une observation « à examiner » se marque examinée ; une non-conformité, jamais
      await g.click('#resultat .et-bloc:not([hidden]) .et-dispo');
      await g.waitForTimeout(150);
      const avantJ = await g.evaluate(() => ({ warn: document.querySelectorAll('#resultat .et-bloc:not([hidden]) .et-obs.v [data-justifier]').length,
        nok: document.querySelectorAll('#resultat .et-bloc:not([hidden]) .et-obs.r').length,
        nokBouton: document.querySelectorAll('#resultat .et-bloc:not([hidden]) .et-obs.r [data-justifier]').length }));
      await g.click('#resultat .et-bloc:not([hidden]) .et-obs.v [data-justifier]');
      await g.fill('#resultat .et-jf textarea', 'Barres de montage Ø8 prévues au plan.');
      await g.click('#resultat [data-just-valider]');
      await tranquille();
      await g.waitForTimeout(200);
      const apresJ = await g.evaluate(() => { const id = new URLSearchParams(location.search).get('note');
        return { justifs: JSON.parse(localStorage.getItem('stab.notes.v1'))[id].etat.poutres[0].sections[0].justifs,
          j: [...document.querySelectorAll('#resultat .et-bloc:not([hidden]) .et-obs.j')].map((x) => x.textContent.replace(/\s+/g, ' ').trim()) }; });
      verif('pilote : une observation « à examiner » se marque examinée, sa justification gardée dans la note ; une non-conformité n\'a pas ce bouton',
        avantJ.warn >= 1 && avantJ.nok >= 1 && avantJ.nokBouton === 0 && apresJ.justifs && Object.values(apresJ.justifs)[0].texte === 'Barres de montage Ø8 prévues au plan.'
        && apresJ.j.length === 1 && apresJ.j[0].includes('Examinée — justifiée'), JSON.stringify({ avantJ, apresJ }));
      await g.screenshot({ path: path.join(OUT, 'site_pilote_liste.png') });
      // ---- le NOM se modifie dans la ligne de la poutre, en tête du panneau : UN clic y pose le curseur ; Entrée l'écrit
      // dans la note (la liste des poutres et la tête des résultats suivent) ; Échap rend l'ancien nom ; un nom vide est
      // refusé (un message, l'ancien nom revient, rien n'est écrit) ; une saisie directe aussi
      const nomNote = () => g.evaluate((s) => { const id = new URLSearchParams(location.search).get('note');
        const l = document.querySelector(s), on = l.querySelector('.et-elt-liste .et-mn-l .et-elt-i.on');
        return { note: JSON.parse(localStorage.getItem('stab.notes.v1'))[id].etat.poutres[0].nom, champ: l.querySelector('input.et-elt-nom').value,
          liste: `${on.querySelector('.nom').textContent} ${on.querySelector('.dim').textContent}`.replace(/\s+/g, ' ').trim(),
          rp: document.querySelector('#resultat .et-rp b').textContent }; }, LIGNE);
      const aFocus = () => g.evaluate((s) => !!document.activeElement && document.activeElement.matches(s), NOM);
      const lireToast = () => g.evaluate(() => { const t = document.getElementById('toast'); return { vu: t.checkVisibility(), texte: t.textContent, erreur: t.classList.contains('erreur') }; });
      await g.click(NOM);
      const rn0 = { focus: await aFocus() };
      await g.keyboard.press('Control+a');
      await g.keyboard.type('V1 bis');
      await g.keyboard.press('Enter');
      await tranquille();
      await g.waitForTimeout(200);
      const rn1 = { ...(await nomNote()), focus: await aFocus() };
      verif('pilote : un clic sur le nom (ligne de la poutre, en-tête du panneau) y pose le curseur ; « V1 bis » + Entrée l\'écrit dans la note — la liste des poutres et la tête des résultats suivent',
        rn0.focus && rn1.note === 'V1 bis' && rn1.champ === 'V1 bis' && rn1.liste === 'V1 bis · 20 × 40 cm' && rn1.rp === 'V1 bis' && !rn1.focus, JSON.stringify({ rn0, rn1 }));
      await g.click(NOM);
      await g.keyboard.press('Control+a');
      await g.keyboard.type('Brouillon');
      await g.keyboard.press('Escape');
      await g.waitForTimeout(250);
      const rnE = { ...(await nomNote()), focus: await aFocus() };
      await g.click(NOM);
      await g.keyboard.press('Control+a');
      await g.keyboard.press('Backspace');
      await g.keyboard.press('Enter');
      await g.waitForTimeout(300);
      const rnV = { ...(await nomNote()), toast: await lireToast() };
      verif('pilote : Échap rend l\'ancien nom (« V1 bis », rien n\'est écrit) ; un nom vide est refusé — « Un nom ne peut pas être vide », l\'ancien nom revient, la note le garde',
        rnE.champ === 'V1 bis' && rnE.note === 'V1 bis' && !rnE.focus && rnV.champ === 'V1 bis' && rnV.note === 'V1 bis' && rnV.rp === 'V1 bis'
        && rnV.toast.vu && rnV.toast.erreur && /Un nom ne peut pas être vide/.test(rnV.toast.texte), JSON.stringify({ rnE, rnV }));
      await g.fill(NOM, 'V1');
      await g.press(NOM, 'Enter');
      await tranquille();
      await g.waitForTimeout(200);
      const rn2 = await nomNote();
      verif('pilote : une saisie directe dans le nom (« V1 ») l\'écrit aussi', rn2.note === 'V1' && rn2.champ === 'V1' && rn2.liste === 'V1 · 20 × 40 cm' && rn2.rp === 'V1', JSON.stringify(rn2));
      // ---- copier, la liste, supprimer : les gestes de la ligne. « Copier » (une icône) insère la copie après la poutre et
      // l'ouvre ; la liste (le chevron, « 2 » dessus) montre les deux, l'ouverte cochée, s'ouvre dans l'écran et ouvre
      // l'autre ; « Supprimer » demande confirmation — refusée, rien ne change ; acceptée, la poutre part — et s'éteint
      // quand une seule reste
      await g.click(`${LIGNE} [data-dupliquer-index="0"]`);
      await tranquille();
      await g.waitForTimeout(200);
      const cp = { ...(await etatLigne()), liste: await liste() };
      const lgCp = await ligneElement(g);
      const mn = await listeElement(g);
      await g.screenshot({ path: path.join(OUT, 'site_poutre_ligne_element.png') });
      await g.click(`${LIGNE} .et-elt-liste .et-mn-l [data-activer="0"]`);
      await tranquille();
      await g.waitForTimeout(200);
      const ouv = { ...(await etatLigne()), liste: await liste(), ferme: await g.$eval(`${LIGNE} .et-elt-liste .et-mn-l`, (x) => x.hidden) };
      verif('pilote : « Copier » insère la copie et l\'ouvre — « V1 (copie) » dans la ligne et en tête des résultats, « 2 » sur le bouton de la liste, supprimer allumé ; la ligne tient toujours dans l\'en-tête',
        cp.n === '2' && cp.compte === '2' && cp.nom === 'V1 (copie)' && cp.rp === 'V1 (copie)' && cp.liste === 'V1,V1 (copie)*' && cp.supprimer && lgCp && !lgCp.fautes.length && lgCp.nomEntier,
        JSON.stringify({ cp, lgCp }));
      verif('pilote : la liste des poutres s\'ouvre dans l\'écran (les deux, l\'ouverte cochée, « Ajouter une poutre », chaque entrée atteinte) ; elle ouvre « V1 » et se referme',
        mn.vu && mn.ouvert && mn.dedans && mn.touche && mn.items === 'V1,V1 (copie)*' && mn.ajouter === 'Ajouter une poutre' && mn.compte === '2'
        && ouv.nom === 'V1' && ouv.rp === 'V1' && ouv.liste === 'V1*,V1 (copie)' && ouv.ferme, JSON.stringify({ mn, ouv }));
      await g.click(`${LISTE_ELT} [data-menu]`);
      await g.click(`${LIGNE} .et-elt-liste .et-mn-l [data-activer="1"]`);
      await tranquille();
      await g.waitForTimeout(200);
      const msgs = [];
      g.once('dialog', (d) => { msgs.push(d.message()); d.dismiss(); });
      await g.click(`${LIGNE} [data-supprimer="1"]`);
      await g.waitForTimeout(400);
      const refuse = { ...(await etatLigne()), liste: await liste() };
      g.once('dialog', (d) => { msgs.push(d.message()); d.accept(); });
      await g.click(`${LIGNE} [data-supprimer="1"]`);
      await tranquille();
      await g.waitForTimeout(200);
      const sup = { ...(await etatLigne()), liste: await liste() };
      verif('pilote : « Supprimer » demande confirmation (« Supprimer la poutre « V1 (copie) » de la note ? ») — refusée, rien ne change ; acceptée, la poutre part : « V1 » reste, seule, supprimer s\'éteint, le compte disparaît',
        msgs.length === 2 && msgs.every((x) => x === 'Supprimer la poutre « V1 (copie) » de la note ?') && refuse.n === '2' && refuse.nom === 'V1 (copie)' && refuse.liste === 'V1,V1 (copie)*'
        && sup.n === '1' && sup.nom === 'V1' && sup.rp === 'V1' && sup.liste === 'V1*' && !sup.supprimer && sup.compte === '', JSON.stringify({ msgs, refuse, sup }));
      // ---- la BIBLIOTHÈQUE de la note (docs/site/BIBLIOTHEQUES.md § 2.4, § 2.5) : le bouton du ruban ouvre un grand panneau,
      // prérempli depuis la poutre ; « Utiliser cette valeur » écrit c (une saisie ordinaire) ; « Inclure dans la note »
      // ajoute une fiche (bloc « Justifications », vue J1) ; Échap referme et rend le focus ; la note PDF et le .stab
      // emportent la fiche ; le menu ⋯ de la fiche la retire
      const bibPret = () => g.waitForFunction(() => { const p = document.getElementById('et-bibliotheque');
        return p && !p.hidden && p.querySelector('#bib-corps').getAttribute('aria-busy') === 'false' && p.querySelector('#bib-tableau .cur') && p.querySelector('.bib-val'); }, null, { timeout: 60000 });
      await g.click('.top [data-action="bibliotheque"]');
      await bibPret();
      await g.waitForTimeout(250);
      const bb = await g.evaluate(() => { const p = document.getElementById('et-bibliotheque'), c = p.querySelector('.et-bib-c').getBoundingClientRect(), u = p.querySelector('[data-utiliser]');
        return { l: Math.round(c.width), t: Math.round(c.height), dedans: c.left >= 0 && c.right <= innerWidth && c.top >= 0 && c.bottom <= innerHeight,
          rubrique: p.querySelector('.bib-m.on').dataset.rubrique, classe: p.querySelector('[data-param="classe"]').value, phi: p.querySelector('[data-param="phi"]').value,
          element: (p.querySelector('.seg[data-param="element"] button.on') || {}).dataset?.valeur, utiliser: u.textContent.trim(), grise: u.disabled, titre: u.title,
          tableau: p.querySelector('#bib-tableau').scrollHeight <= p.querySelector('#bib-tableau').clientHeight + 1 }; });
      verif('pilote : « Bibliothèque » ouvre un grand panneau dans l\'écran, sur « Enrobages », prérempli depuis la poutre (poutre, C30/37, Ø 16), le tableau entier ; « Utiliser cette valeur » nomme c',
        bb.dedans && bb.l >= 1100 && bb.t >= 700 && bb.rubrique === 'enrobages' && bb.classe === 'C30/37' && bb.phi === '16' && bb.element === 'poutre' && bb.tableau
        && !bb.grise && /^Utiliser cette valeur · c = [\d,]+ cm$/.test(bb.utiliser) && /c enrobage/.test(bb.titre), JSON.stringify(bb));
      await g.screenshot({ path: path.join(OUT, 'site_pilote_bibliotheque.png') });
      const cAvant = await g.$eval('#donnees input[data-chemin="enrobage"]', (x) => x.value);
      const cBib = bb.utiliser.replace(/^.*c = /, '').replace(/ cm$/, '');
      await g.click('#et-bibliotheque [data-utiliser]');
      await tranquille();
      await bibPret();
      await g.waitForTimeout(250);
      const cApres = await g.$eval('#donnees input[data-chemin="enrobage"]', (x) => x.value);
      verif('pilote : « Utiliser cette valeur » écrit c_nom (en cm) dans « c enrobage » de la poutre, le panneau reste ouvert et se relit depuis la note',
        cApres === cBib && cApres !== cAvant && !(await g.$eval('#et-bibliotheque', (x) => x.hidden)) && (await g.$eval('#et-bibliotheque [data-utiliser]', (x) => x.textContent.trim())) === bb.utiliser,
        JSON.stringify({ cAvant, cBib, cApres }));
      await g.click('#et-bibliotheque [data-inclure="fiche"]');
      await tranquille();
      await g.waitForTimeout(300);
      await g.keyboard.press('Escape');
      await g.waitForTimeout(150);
      const fi = await g.evaluate(() => { const id = new URLSearchParams(location.search).get('note'); const n = JSON.parse(localStorage.getItem('stab.notes.v1'))[id];
        return { ferme: document.getElementById('et-bibliotheque').hidden, fiches: (n.etat.fiches || []).map((f) => f.titre), bloc: (document.querySelector('#donnees .et-fiches .n') || {}).textContent,
          onglet: !!document.querySelector('#vues [data-vue="fiche-0"]'), focus: !!document.activeElement && document.activeElement.matches('.top [data-action="bibliotheque"]') }; });
      // l'en-tête du bloc, VU (relecture du 10/11/2026 : son style était parti avec l'ancienne arborescence, l'œil lisait
      // « Justifications1 ») : en capitales, à sa hauteur, le compte en pastille détachée du mot
      const tj = await g.evaluate(() => { const h = document.querySelector('#donnees .et-fiches > div:first-child'), n = h && h.querySelector('.n'), t = h && h.querySelector('span');
        if (!h || !n || !t) return null;
        const r = h.getBoundingClientRect(), rn = n.getBoundingClientRect(), rt = t.getBoundingClientRect();
        return { capitales: getComputedStyle(h).textTransform === 'uppercase', h: Math.round(r.height), ecart: Math.round(rn.left - rt.right),
          pastille: getComputedStyle(n).backgroundColor !== 'rgba(0, 0, 0, 0)', vu: h.checkVisibility({ visibilityProperty: true, opacityProperty: true }) }; });
      verif('pilote : l\'en-tête du bloc des justifications se lit « JUSTIFICATIONS 1 » — en capitales, à sa hauteur (24 px et plus), le compte en pastille détachée du mot',
        !!tj && tj.vu && tj.capitales && tj.h >= 24 && tj.ecart >= 4 && tj.pastille, JSON.stringify(tj));
      await g.click('#donnees [data-vue-fiche="fiche-0"]');
      await g.waitForTimeout(250);
      const vf = await g.evaluate(() => { const v = document.querySelector('#stage .view.on'); const f = v && v.querySelector('.et-fiche'); const r = f && f.getBoundingClientRect();
        return { vue: v && v.dataset.vue, titre: f && f.querySelector('.et-fiche-ht b').textContent, visible: !!r && r.width > 400 && r.height > 200 && r.top >= 0,
          lignes: f ? f.querySelectorAll('.et-fiche-t tr').length : 0, extrait: !!(f && f.querySelector('.et-fiche-xt td.cur')) }; });
      verif('pilote : « Inclure dans la note » ajoute une fiche (état, bloc « Justifications 1 », onglet J1) ; Échap referme et rend le focus ; la fiche se lit au centre (lignes, extrait, case)',
        fi.ferme && fi.fiches.length === 1 && /^Enrobage poutre/.test(fi.fiches[0]) && fi.bloc === '1' && fi.onglet && fi.focus
        && vf.vue === 'fiche-0' && vf.titre === fi.fiches[0] && vf.visible && vf.lignes >= 6 && vf.extrait, JSON.stringify({ fi, vf }));
      await g.screenshot({ path: path.join(OUT, 'site_pilote_justification.png') });
      // la note PDF, faite dans le navigateur — avec la page des justifications et la fiche J1
      const [pdf] = await Promise.all([g.waitForEvent('download', { timeout: 120000 }), g.click('.top [data-action="pdf"]')]);
      const fpdf = path.join(OUT, 'site_pilote_note.pdf');
      await pdf.saveAs(fpdf);
      const tete = fs.readFileSync(fpdf).subarray(0, 5).toString();
      const txtPdf = require('child_process').execSync(`pdftotext -layout "${fpdf}" -`, { encoding: 'utf8' });
      verif('pilote : « Note PDF » télécharge la note de calcul (PDF fait dans le navigateur), avec la page « Justifications de la bibliothèque » et la fiche J1',
        /\.pdf$/.test(pdf.suggestedFilename()) && tete === '%PDF-' && fs.statSync(fpdf).size > 30000 && /Justifications de la bibliothèque/.test(txtPdf) && /Enrobage poutre/.test(txtPdf),
        `${pdf.suggestedFilename()} · ${tete} · ${txtPdf.length} caractères`);
      // le .stab : un nom qui finit par .stab (jamais .stab.json), toute la note dedans — la fiche aussi
      const [stab] = await Promise.all([g.waitForEvent('download'), g.click('.top [data-action="exporter"]')]);
      const fstab = path.join(OUT, 'site_pilote.stab');
      await stab.saveAs(fstab);
      const lu = JSON.parse(fs.readFileSync(fstab, 'utf8'));
      verif('pilote : « .stab » enregistre « ….stab » (pas de « .json »), avec toute la note (la fiche comprise)', /\.stab$/.test(stab.suggestedFilename()) && lu.format === 'stab' && lu.note.etat.poutres[0].sections[0].V === 40
        && (lu.note.etat.fiches || []).length === 1, stab.suggestedFilename());
      // le menu ⋯ de la fiche la retire : plus de bloc, plus d'onglet, plus de clé « fiches » dans l'état
      await g.click('#donnees .et-fi[data-fiche="0"] [data-menu]');
      await g.click('#donnees .et-fi[data-fiche="0"] .et-mn-l [data-fiche-retirer="0"]');
      await tranquille();
      await g.waitForTimeout(200);
      verif('pilote : le menu ⋯ de la fiche la retire — plus de bloc « Justifications », plus d\'onglet J1, l\'état sans clé « fiches »',
        !(await g.$('#donnees .et-fiches')) && !(await g.$('#vues [data-vue="fiche-0"]'))
        && (await g.evaluate(() => { const id = new URLSearchParams(location.search).get('note'); return !('fiches' in JSON.parse(localStorage.getItem('stab.notes.v1'))[id].etat); })));
      // « Enregistrer comme note… » : le nom, le chantier, le dossier
      await g.click('.top [data-ranger]');
      verif('pilote : « Classer la note… » ouvre la fenêtre, le nom déjà rempli', (await g.isVisible('#et-rangement')) && (await g.inputValue('#et-rg-nom')) === 'Poutres béton armé');
      await g.fill('#et-rg-nom', 'Poutres R+2');
      await g.fill('#et-rg-chantier', 'Réalex');
      await g.fill('#et-rg-dossier', 'Étude de la dalle');
      await g.click('#et-rg-form [type=submit]');
      await g.waitForTimeout(200);
      const r = await g.evaluate(() => {
        const id = new URLSearchParams(location.search).get('note'), n = JSON.parse(localStorage.getItem('stab.notes.v1'))[id];
        return { nom: n.nom, chantier: n.chantier, dossier: n.dossier, entete: document.getElementById('nom-note').value, fil: document.getElementById('fil-chantier').textContent,
          cartouche: [...document.querySelectorAll('#stage .view.on .cart b')].map((x) => x.textContent).slice(0, 2).join(' | '), ouverte: !document.getElementById('et-rangement').hidden };
      });
      verif('pilote : « Enregistrer comme note » écrit le nom, le chantier et le dossier ; l\'en-tête et le cartouche les disent',
        r.nom === 'Poutres R+2' && r.chantier === 'Réalex' && r.dossier === 'Étude de la dalle' && r.entete === 'Poutres R+2' && r.fil.includes('Réalex')
        && r.cartouche === 'Poutres R+2 | Réalex' && !r.ouverte, JSON.stringify(r));
      // « Ajouter une poutre » (la dernière entrée de la liste) : un deuxième élément, ouvert
      await g.click(`${LISTE_ELT} [data-menu]`);
      await g.click(`${LIGNE} .et-elt-liste .et-mn-l [data-ajouter]`);
      await tranquille();
      await g.waitForTimeout(200);
      const aj = { ...(await etatLigne()), liste: await liste() };
      verif('pilote : « Ajouter une poutre » (dans la liste) ajoute une poutre et l\'ouvre — « V2 » dans la ligne et en tête des résultats, la liste en montre deux, « 2 » sur son bouton',
        aj.n === '2' && aj.nom === 'V2' && aj.rp === 'V2' && aj.liste === 'V1,V2*' && aj.compte === '2' && aj.supprimer, JSON.stringify(aj));
      // les colonnes : repli (la toile gagne la place), poignée (la largeur suit et se garde)
      const l0 = await g.$eval('.canvas .stage', (x) => x.getBoundingClientRect().width);
      // (lot 4 : « Replier les données » est en haut à gauche du DESSIN, comme la dalle — construire.OUTILS_AU_DESSIN ; le
      //  harnais suit, il le cherchait dans l'en-tête des données)
      await g.click('.ctool > .et-outils [data-coll="g"]');
      await g.waitForTimeout(400);
      const l1 = await g.$eval('.canvas .stage', (x) => x.getBoundingClientRect().width);
      const bande = await g.$eval('.panel.left', (x) => { const q = x.getBoundingClientRect(); return { l: Math.round(q.width), t: Math.round(q.height) }; });
      verif('pilote : les données se replient en une bande sur toute la hauteur, la toile gagne la place', l1 > l0 + 150 && bande.l <= 50 && bande.t > 600, JSON.stringify({ l0, l1, bande }));
      await g.click('.ctool > .et-outils [data-coll="g"]');
      await g.waitForTimeout(400);
      const w0 = await g.$eval('.panel.left', (x) => x.getBoundingClientRect().width);
      // on vise le TRAIT (le bord du panneau), comme à la main
      const h = await g.$eval('.panel.left', (x) => { const q = x.getBoundingClientRect(); return { x: q.right - 0.5, y: q.top + 300 }; });
      await g.mouse.move(h.x, h.y);
      await g.mouse.down();
      await g.mouse.move(h.x + 80, h.y, { steps: 8 });
      await g.mouse.up();
      await g.waitForTimeout(200);
      const w1 = await g.$eval('.panel.left', (x) => x.getBoundingClientRect().width);
      await g.reload();
      await pretEcran(g, { exigerPret: true });
      const w2 = await g.$eval('.panel.left', (x) => x.getBoundingClientRect().width);
      verif('pilote : la poignée élargit les données de 80 px, et la largeur se garde au rechargement', Math.abs(w1 - w0 - 80) <= 2 && Math.abs(w2 - w1) <= 1, JSON.stringify({ w0, w1, w2 }));
      await g.dblclick('.bench > .et-poignee[data-poignee="g"]');
      // un enregistrement de l'écran Streamlit (poutre_ba.json) s'ouvre : une note du site, la poutre traduite
      const fst = path.join(OUT, 'poutre_ba.json');
      fs.writeFileSync(fst, JSON.stringify({ version: '2.39', beams: [{ id: 1, nom: 'Poutre 1', sections: [{ id: 1, nom: 'A' }] }],
        values: { b1_b: 25, b1_h: 55, b1_beton: 'C25/30', b1_sec1_M_inf: 95, b1_sec1_V: 50, b1_sec1_nlits_inf: 2, b1_sec1_n_as_inf: 3, 'b1_sec1_ø_as_inf': 16 } }));
      m0 = await montage(g);
      await Promise.all([g.waitForNavigation(), g.setInputFiles('#ouvrir', fst)]);
      await pretEcran(g, { apres: m0, exigerPret: true });
      await tranquille();
      const st = await g.evaluate(() => { const id = new URLSearchParams(location.search).get('note'); const n = JSON.parse(localStorage.getItem('stab.notes.v1'))[id];
        return { nom: n.nom, p: n.etat && n.etat.poutres && n.etat.poutres[0] }; });
      verif('pilote : un enregistrement Streamlit (poutre_ba.json) s\'ouvre en note du site, la poutre traduite',
        st.nom === 'poutre_ba' && st.p && st.p.b === 25 && st.p.beton === 'C25/30' && st.p.sections[0].inf.length === 2, JSON.stringify(st).slice(0, 200));
      // rouverte depuis l'accueil, la note est reprise (aucune nouvelle note ne s'écrit)
      await ouvrir(g, `${BASE}/index.html`);
      const avant = await nNotes();
      m0 = await montage(g);
      await Promise.all([g.waitForNavigation(), g.click('#recentes .rcard >> nth=1')]);
      await pretEcran(g, { apres: m0, exigerPret: true });
      verif('pilote : rouverte depuis « Reprendre », la note est la même (aucune autre ne s\'écrit)',
        (await nNotes()) === avant && (await g.inputValue('#nom-note')) === 'Poutres R+2' && (await g.$eval(LIGNE, (x) => x.dataset.elements)) === '2');
      await g.screenshot({ path: path.join(OUT, 'site_pilote_reprise.png') });
      verif('pilote : aucune erreur JavaScript', !g.erreurs.length, g.erreurs.join(' | ').slice(0, 300));
    } catch (x) {
      verif('pilote : le parcours va au bout', false, String(x.message).split('\n').slice(0, 3).join(' | '));
      await g.screenshot({ path: path.join(OUT, 'site_pilote_echec.png') }).catch(() => {});
    }
    await c.close();
  }

  // ---------------------------------------------------------------- « Détailler dans Taux d'armature » (poutre → taux)
  // Une poutre dont l'option « Taux d'armature » est allumée porte, sous son nom, le bouton qui l'envoie dans le module
  // détaillé (docs/site/LOT_Q_QUATRE_MODULES.md § 6.2). Éteint — et il dit pourquoi — tant qu'une section n'a pas de
  // longueur : un clic n'y fait rien. Allumé, il crée UNE note « Taux d'armature » (même chantier, nommée d'après la
  // poutre), l'ouvre, et le module détaillé dit d'où vient la poutre et quand ; la note de la poutre n'est pas touchée.
  // Au PC et au téléphone (R1 : le bouton s'atteint aux deux formats, à hauteur de doigt). Captures : site_envoi_*.png.
  //   filtre « envoi » (joué aussi par « pilote »)
  if (!FILTRE || FILTRE === 'pilote' || FILTRE === 'envoi') {
    const POUTRE_ENVOI = { nom: 'V1', b: 30, h: 60, enrobage: 3, taux: { actif: true },
      sections: [{ nom: 'A', M_inf: 120, V: 60, inf: [{ n: 3, d: 20 }], sup: [{ n: 2, d: 12 }], etriers: [{ type: 'etrier', d: 8 }, { type: 'epingle', d: 8 }], pas: 20, longueur: 4 },
        { nom: 'B', M_sup: 95, V: 120, inf: [{ n: 2, d: 20 }], sup: [{ n: 4, d: 16 }], etriers: [{ type: 'etrier', d: 8 }], pas: 10, longueur: 2 }] };
    for (const [format, options, tel] of [['PC 1440', { viewport: { width: 1440, height: 900 } }, false], ['téléphone', { ...devices['iPhone 13'] }, true]]) {
      const c = await b.newContext(options);
      const g = await c.newPage();
      g.erreurs = [];
      g.on('pageerror', (e) => g.erreurs.push(e.message));
      g.on('console', (m) => { if (m.type() === 'error') g.erreurs.push(m.text().slice(0, 300)); });
      const tranquille = () => g.waitForFunction(() => !document.querySelector('.calcule.on'), null, { timeout: 60000 });
      const notes = () => g.evaluate(() => { try { return JSON.parse(localStorage.getItem('stab.notes.v1') || '{}'); } catch (e) { return {}; } });
      const semer = (id, poutre) => g.evaluate(([i, p]) => { const k = 'stab.notes.v1', ns = JSON.parse(localStorage.getItem(k) || '{}'), t = Date.now() - 60000;
        ns[i] = { id: i, module: 'poutre', nom: 'Poutres du R+1', chantier: 'Réalex', dossier: '', indice: 'A', cree: t, modifie: t,
          etat: { version: 1, poutres: [p], actif: 0 }, resume: null, vignette: '' };
        localStorage.setItem(k, JSON.stringify(ns)); }, [id, poutre]);
      const bouton = () => g.evaluate(() => { const x = document.querySelector('#resultat [data-transmettre]');
        return x ? { vers: x.dataset.transmettre, eteint: x.disabled, vu: x.checkVisibility({ visibilityProperty: true, opacityProperty: true }),
          h: Math.round(x.getBoundingClientRect().height), texte: x.textContent.replace(/\s+/g, ' ').trim() } : null; });
      const versResultat = async () => { if (tel) { await g.click('.mtabs [data-onglet="resultat"]'); await g.waitForTimeout(200); } };
      try {
        await ouvrir(g, `${BASE}/index.html`);
        const sans = JSON.parse(JSON.stringify(POUTRE_ENVOI));
        delete sans.sections[1].longueur;
        await semer('envoi-sans', sans);
        await semer('envoi-avec', POUTRE_ENVOI);
        // ---- une section sans longueur : éteint, il dit pourquoi, et un clic n'y fait rien
        await pretEcran(g, { apres: await ouvrir(g, `${BASE}/poutre?note=envoi-sans`) });
        await tranquille();
        await versResultat();
        let bt = await bouton();
        verif(`envoi · ${format} : une section sans longueur — le bouton « Détailler dans Taux d'armature » se voit, éteint, et dit pourquoi`,
          !!bt && bt.vers === 'taux' && bt.vu && bt.eteint && /Détailler dans Taux d'armature/.test(bt.texte) && /longueur/.test(bt.texte), JSON.stringify(bt));
        const adresse = g.url();
        await g.$eval('#resultat [data-transmettre]', (x) => { x.click(); x.dispatchEvent(new MouseEvent('click', { bubbles: true, cancelable: true })); });
        await g.waitForTimeout(700);
        verif(`envoi · ${format} : éteint, un clic n'y fait rien (même adresse, aucune note créée)`,
          g.url() === adresse && Object.keys(await notes()).length === 2, `${g.url()} · ${Object.keys(await notes()).length} notes`);
        // ---- chaque section a sa longueur : le bouton envoie la poutre
        await pretEcran(g, { apres: await ouvrir(g, `${BASE}/poutre?note=envoi-avec`) });
        await tranquille();
        await versResultat();
        bt = await bouton();
        verif(`envoi · ${format} : chaque section a sa longueur — le bouton est allumé${tel ? ', à hauteur de doigt (44 px)' : ''}`,
          !!bt && bt.vers === 'taux' && bt.vu && !bt.eteint && (!tel || bt.h >= 44), JSON.stringify(bt));
        await g.screenshot({ path: path.join(OUT, `site_envoi_${tel ? 'tel' : 'pc'}_poutre.png`) });
        const avant = await notes();
        const m0 = await montage(g);
        await g.click('#resultat [data-transmettre]');
        await g.waitForFunction(() => /taux-armature/.test(location.pathname), null, { timeout: 60000 });
        await pretEcran(g, { apres: m0 });
        await tranquille();
        const apres = await notes();
        const neuves = Object.values(apres).filter((n) => !avant[n.id]);
        const id = new URLSearchParams(new URL(g.url()).search).get('note');
        verif(`envoi · ${format} : UNE note « Taux d'armature » est créée et ouverte — nommée d'après la poutre, dans le même chantier`,
          neuves.length === 1 && neuves[0].module === 'taux' && neuves[0].id === id && neuves[0].nom === 'V1 · taux d\'armature' && neuves[0].chantier === 'Réalex',
          JSON.stringify(neuves.map((n) => [n.module, n.nom, n.chantier, n.id === id])));
        verif(`envoi · ${format} : la note de la poutre n'est pas touchée (même état, même date)`,
          !!apres['envoi-avec'] && JSON.stringify(apres['envoi-avec'].etat) === JSON.stringify(avant['envoi-avec'].etat) && apres['envoi-avec'].modifie === avant['envoi-avec'].modifie);
        await versResultat();
        const recu = await g.evaluate(() => ({ jour: new Date().toLocaleDateString('fr-BE'),
          res: document.querySelector('#resultat').textContent.replace(/\s+/g, ' '),
          vu: document.querySelector('#resultat').checkVisibility({ visibilityProperty: true, opacityProperty: true }) }));
        verif(`envoi · ${format} : le module détaillé dit d'où vient la poutre et quand (« reçue de la poutre V1, le ${recu.jour} »)`,
          recu.vu && recu.res.includes(`reçue de la poutre V1, le ${recu.jour}`), recu.res.slice(0, 220));
        verif(`envoi · ${format} : la poutre reçue est calculée (30 × 60, 6,00 m, un taux en kg/m³)`,
          /30\s*×\s*60/.test(recu.res) && /6,00/.test(recu.res) && /\d\s*kg\/m³/.test(recu.res), recu.res.slice(0, 220));
        await g.screenshot({ path: path.join(OUT, `site_envoi_${tel ? 'tel' : 'pc'}_taux.png`) });
        verif(`envoi · ${format} : aucune erreur JavaScript`, !g.erreurs.length, g.erreurs.join(' | ').slice(0, 300));
      } catch (e) { verif(`envoi · ${format} : le parcours va au bout`, false, String(e.message).split('\n')[0]); }
      await c.close();
    }
  }

  // ---------------------------------------------------------------- les poignées d'un cadre, AU DOIGT (tablette)
  // Signalé par l'ingénieur (11/2026) : sur tablette, les poignées se voient mais ne bougent pas — le navigateur prenait
  // l'appui pour faire défiler la page et annulait le glisser (pointercancel). Les événements tactiles sont ceux de
  // Chromium (CDP Input.dispatchTouchEvent), avec leurs gestes par défaut : un glisser à la souris ne le voit pas.
  if (!FILTRE || FILTRE === 'pilote' || FILTRE === 'doigt') {
    const c = await b.newContext({ viewport: { width: 1180, height: 820 }, hasTouch: true, isMobile: true });
    const g = await c.newPage();
    g.erreurs = [];
    g.on('pageerror', (e) => g.erreurs.push(e.message));
    try {
      await pretEcran(g, { apres: await ouvrir(g, `${BASE}/poutre.html`) });
      const tranquille = () => g.waitForFunction(() => !document.querySelector('.calcule.on'), null, { timeout: 60000 });
      const cdp = await c.newCDPSession(g);
      const touche = (type, x, y) => cdp.send('Input.dispatchTouchEvent', { type, touchPoints: type === 'touchEnd' ? [] : [{ x, y }] });
      if (!(await g.$eval('#donnees .sec[data-sec="arm"]', (x) => x.classList.contains('open')))) await g.click('#donnees .sec[data-sec="arm"] > .sechd');
      await g.fill('#donnees input[data-chemin="sections/0/inf/0/n"]', '4');
      await g.press('#donnees input[data-chemin="sections/0/inf/0/n"]', 'Enter');
      await tranquille();
      await g.waitForTimeout(300);
      const etriers = () => g.evaluate(() => { const id = new URLSearchParams(location.search).get('note'); const n = JSON.parse(localStorage.getItem('stab.notes.v1') || '{}')[id]; return n ? n.etat.poutres[0].sections[0].etriers : null; });
      // choisir le cadre d'un appui sur son trait, puis glisser la poignée « a » (sur la 4e barre) jusqu'à la 3e
      const tr = await g.$eval('#stage .view.on .pc.cadre[data-cadre="0"] path', (x) => { const q = x.getBoundingClientRect(); return { x: q.left + 2, y: q.top + q.height / 2 }; });
      await touche('touchStart', tr.x, tr.y);
      await g.waitForTimeout(60);
      await touche('touchEnd');
      await g.waitForTimeout(250);
      const h = await g.$eval('#stage .view.on .pc.cadre.et-sel .poignee[data-bout="a"] .o', (x) => { const q = x.getBoundingClientRect(); return { x: q.left + q.width / 2, y: q.top + q.height / 2 }; });
      const b3 = await g.evaluate(() => { const cs = [...document.querySelectorAll('#stage .view.on .pc.lit[data-sel$=".lit-inf-0"] > circle')]; cs.sort((u, v) => +u.getAttribute('cx') - +v.getAttribute('cx')); const q = cs[2].getBoundingClientRect(); return { x: q.left + q.width / 2, y: q.top + q.height / 2 }; });
      await g.evaluate(() => { window.__annule = 0; window.addEventListener('pointercancel', () => { window.__annule += 1; }, true); });
      await touche('touchStart', h.x, h.y);
      for (let i = 1; i <= 10; i++) { await touche('touchMove', h.x + (b3.x - h.x) * i / 10, h.y); await g.waitForTimeout(30); }
      await touche('touchEnd');
      await tranquille().catch(() => {});
      await g.waitForTimeout(400);
      const apres = await etriers();
      const annule = await g.evaluate(() => window.__annule);
      verif('doigt : sur tablette, la poignée d\'un cadre se glisse au doigt (sans annulation) jusqu\'à la 3e barre — le cadre entoure 1 → 3',
        annule === 0 && apres && apres[0].de === 1 && apres[0].a === 3, JSON.stringify({ annule, apres }));
      // les explications rangées dans ⓘ (données condensées) : au doigt, pas de survol — un appui ouvre la bulle, un second
      // la ferme ; le LIBELLÉ du champ l'ouvre aussi (l'icône seule est une petite cible) ; une autre ⓘ (deux champs sur une
      // ligne) change le texte ; un appui ailleurs la ferme
      const lireBulle = () => g.evaluate(() => { const x = document.querySelector('.aide-bulle'); const q = x && x.getBoundingClientRect();
        return { vu: !!x && x.checkVisibility({ visibilityProperty: true, opacityProperty: true }), texte: x ? x.textContent : '',
          dedans: !!q && q.left >= 0 && q.top >= 0 && q.right <= innerWidth && q.bottom <= innerHeight }; });
      // (UI1, 13/11/2026 : une seule rubrique ouverte — l'aide de l'enrobage est dans « Poutre », celle du jeu dans
      //  « Options » : chacune s'ouvre à son tour ; le harnais suit, il les ouvrait ensemble. Lot 3, la règle de position :
      //  l'aide du jeu de pose dit la tolérance de pose — c'était « Ajouté sous le lit 1 » ; le harnais suit)
      const ouvrirRub = async (k) => { if (!(await g.$eval(`#donnees .sec[data-sec="${k}"]`, (x) => x.classList.contains('open')))) await g.tap(`#donnees .sec[data-sec="${k}"] > .sechd`); };
      await ouvrirRub('pt');
      const enr = '#donnees .row:has(input[data-chemin="enrobage"]) .aide';
      await g.$eval(enr, (x) => x.scrollIntoView({ block: 'center' }));
      await g.waitForTimeout(150);
      await g.tap(enr);
      const b1 = await lireBulle();
      await g.tap(enr);
      const b2 = await lireBulle();
      await g.tap('#donnees .row:has(input[data-chemin="enrobage"]) > label > span:not(.aide):not(.sym)');
      const b2l = await lireBulle();
      await ouvrirRub('op');
      const jeu = '#donnees .row2:has(input[data-chemin="jeu_premier_lit"]) .aide';
      await g.$eval(jeu, (x) => x.scrollIntoView({ block: 'center' }));
      await g.waitForTimeout(150);
      await g.tap(jeu);
      const b3b = await lireBulle();
      // (un appui sur le libellé « Méthode », sans aide, tout près et dans l'écran : rien ne défile, c'est bien l'appui
      // ailleurs qui la ferme)
      await g.tap('#donnees .row.et-meth > label > span');
      const b4 = await lireBulle();
      verif('doigt : une aide ⓘ s\'ouvre d\'un appui (bulle dans l\'écran, son texte), se ferme d\'un second ; le libellé du champ l\'ouvre aussi ; celle d\'un champ à deux par ligne aussi ; un appui ailleurs la ferme',
        // (lot 4 : l'aide de c dit « Du parement au nu de l'étrier. », écrite comme celle des dalles ; le harnais suit)
        b1.vu && b1.dedans && b1.texte.startsWith('Du parement au nu de l\'étrier') && !b2.vu && b2l.vu && b2l.texte.startsWith('Du parement au nu de l\'étrier')
        && b3b.vu && b3b.dedans && b3b.texte.startsWith('La tolérance de pose des barres') && !b4.vu,
        JSON.stringify({ b1, b2, b2l, b3b, b4 }));
      verif('doigt : aucune erreur JavaScript', !g.erreurs.length, g.erreurs.join(' | ').slice(0, 300));
    } catch (x) {
      verif('doigt : le parcours va au bout', false, String(x.message).split('\n').slice(0, 3).join(' | '));
      await g.screenshot({ path: path.join(OUT, 'site_doigt_echec.png') }).catch(() => {});
    }
    await c.close();
  }

  // ---------------------------------------------------------------- les CORNIÈRES d'appui (refonte du 10/11/2026, établi compact)
  // Le module refondu sur la méthode du classeur de l'ingénieur (docs/acier/CORNIERE_DECISIONS.md § 4 ; api_web/corniere.py) :
  // à gauche les quatre rubriques, au centre les quatre vues (coupe, moments, contraintes, élévation), à droite le verdict
  // et trois blocs THÉMATIQUES (Sections, Ancrages, Comparaison). Ce qu'on contrôle, à l'écran : la configuration
  // A puis B (la coupe change : l'aile horizontale passe en haut, le contact C au bas de la cornière — MESURÉ dans le SVG,
  // par la position des pièces R, Y, yc et profil) ; la saisie dx qui change le taux ; le clic sur une pièce du dessin qui
  // ouvre sa rubrique et éclaire sa ligne ; le sélecteur (233 cornières, ✓, ★, les grises hors domaine) et le choix de
  // l'optimale ; le mode équilibre (le pivot y_c dessiné) ; une inégale tapée dans l'autre ordre ; une saisie refusée
  // (toast, valeur rendue) ; une note v1 (modèle lame) rouverte avec son avis ; puis les trois formats — PC 1440,
  // tablette 1024 × 768, iPhone 13 (390 × 844, tactile) — pour A, B et A en équilibre : rien ne déborde, aucun nom coupé
  // (les TITRES des blocs compris : « Ancrages » se réduisait à 6 px sous un état d'en-tête trop long, et « Mode méthode
  // historique (classeur P8) » était coupé en A équilibre — relecture du 10/11/2026), les cibles à 44 px au doigt, les
  // champs en 16 px au téléphone. Les captures : site_corniere_*.png (A, B et A-equilibre aux trois formats, les quatre
  // vues, le sélecteur, la saisie refusée, la note v1).
  // Révision § 9 (10/11/2026 soir, CORNIERE_DECISIONS.md § 9) : le volet « Détails » de la fiche du catalogue, replié par
  // défaut, s'ouvre, survit à un calcul (js/etabli.js le garde) et se referme ; la bascule ELS → ELU change la limite
  // affichée (236,7 → 355 N/mm²) et masque coef et R_ELU, l'ELS les rend ; le support « poutre » fait apparaître ses deux
  // étendues et les distances aux bords dans le bloc Ancrages, la coupe reste un dessin (son contenu est au lot des
  // dessins), une étendue trop courte est refusée (toast, valeur rendue) ; un entraxe saisi se lit dans les positions
  // (e₁ · s · z) ; la saisie libre montre A, B, t, r directement. Les formats jouent aussi ELU et poutre.
  //   filtre « corniere » ; « module:corniere » le rejoue aussi (après le contrôle commun).
  if (!FILTRE || FILTRE === 'corniere' || FILTRE === 'module:corniere') {
    const c = await b.newContext({ viewport: { width: 1440, height: 900 } });
    const g = await c.newPage();
    g.erreurs = [];
    g.on('pageerror', (e) => g.erreurs.push(e.message));
    g.on('console', (m) => { if (m.type() === 'error') g.erreurs.push(m.text().slice(0, 300)); });
    const pretG = (o) => pretEcran(g, o);
    const tranquille = () => g.waitForFunction(() => !document.querySelector('.calcule.on'), null, { timeout: 60000 });
    const ouvrirRub = async (k) => {
      if (!(await g.$eval(`#donnees .sec[data-sec="${k}"]`, (x) => x.classList.contains('open')))) await g.click(`#donnees .sec[data-sec="${k}"] > .sechd`);
      await g.waitForTimeout(80);
    };
    const saisir = async (s, v) => { await g.fill(s, v); await g.press(s, 'Enter'); await tranquille(); await g.waitForTimeout(150); };
    const lireToast = () => g.evaluate(() => { const t = document.getElementById('toast'); return { vu: t && !t.hidden && t.checkVisibility(), texte: t ? t.textContent : '', erreur: !!t && t.classList.contains('erreur') }; });
    const taux = () => g.evaluate(() => { const x = document.querySelector('#resultat .verdict .chip.xl'); return x ? parseFloat(x.textContent.replace(/[^\d,]/g, '').replace(',', '.')) : null; });
    const gouv = () => g.evaluate(() => (document.querySelector('#resultat .verdict .gov b') || {}).textContent || '');
    const blocsVus = () => g.$$eval('#resultat .et-bloc[data-theme]', (bs) => bs.filter((x) => !x.hidden && x.checkVisibility()).map((x) => x.querySelector('.et-bloc-h .n').textContent));
    // la position à l'écran d'une pièce de la coupe (le centre et la taille de sa boîte), null si elle n'y est pas
    const piece = (sel) => g.evaluate((sel) => {
      const e = document.querySelector(`.view.on .draw svg .pc[data-sel="${sel}"]`);
      if (!e) return null;
      const r = e.getBoundingClientRect();
      return { x: Math.round(r.left + r.width / 2), y: Math.round(r.top + r.height / 2), w: Math.round(r.width), h: Math.round(r.height) };
    }, sel);
    // un appui sur une pièce du dessin, comme js/compact.js l'écoute (pointerdown sur la toile, pointerup sans bouger)
    const appuyer = async (sel) => {
      const s = `.view.on .draw svg .pc[data-sel="${sel}"]`;
      await g.dispatchEvent(s, 'pointerdown', { pointerId: 7, pointerType: 'mouse', button: 0, clientX: 20, clientY: 20, bubbles: true, composed: true });
      await g.dispatchEvent(s, 'pointerup', { pointerId: 7, pointerType: 'mouse', button: 0, clientX: 20, clientY: 20, bubbles: true, composed: true });
      await g.waitForTimeout(250);
    };
    try {
      await pretG({ apres: await ouvrir(g, `${BASE}/corniere?${new URLSearchParams({ nom: 'Cornière d\'appui', chantier: 'Essai cornières' })}`) });
      await tranquille();
      // A, méthode historique : la cornière neuve (L 120×120×15, 35 kN, 75 ± 10, 85 ± 5 — les jeux du § 9.4) — η entre 75 et 95 %
      // (84,2 % mesuré ; 95,8 % avec les anciens jeux 20/10), en section 3
      const t0 = await taux();
      const blocsA = await blocsVus();
      verif('cornière A historique : le verdict de la cornière neuve (η entre 75 et 95 %, section 3 · aile verticale), trois blocs thématiques visibles (Sections, Ancrages, Comparaison)',
        t0 > 75 && t0 < 95 && /Section 3/.test(await gouv()) && blocsA.join() === 'Sections,Ancrages,Comparaison', JSON.stringify({ t0, gouv: await gouv(), blocsA }));
      const combs = await g.$$eval('#resultat .et-bloc[data-theme="0"] .el .cmp', (e) => e.map((x) => x.textContent).filter((t) => /charge à X/.test(t)).length);
      verif('cornière : chaque vérification du bloc Sections dit la combinaison de jeux qui la gouverne (« charge à X + 10, ancrage à Y + 5 »)', combs >= 6, `${combs} ligne(s)`);
      // la limite affichée sur la ligne « Cornière » du bloc Sections (ELS : σ_adm = 236,7 N/mm²) ; relue après la bascule ELU
      const limite = () => g.$eval('#resultat .et-bloc[data-theme="0"] .el .cmp', (x) => x.textContent);
      verif('cornière ELS : la ligne Cornière dit σadm = 236,7 et τadm = 136,6 N/mm² (f_y/1,5 et σadm/√3)', /σadm = 236,7/.test(await limite()) && /τadm = 136,6/.test(await limite()), await limite());
      const horsVerdict = await g.$$eval('#resultat .et-bloc[data-theme="0"] .et-mot', (e) => e.map((x) => x.textContent).filter((t) => t === 'hors verdict').length);
      verif('cornière A historique : les deux maxima du congé sont en information, « hors verdict » (le classeur ne les a pas)', horsVerdict === 2, `${horsVerdict}`);
      await g.screenshot({ path: path.join(OUT, 'site_corniere_A_pc.png') });
      // les quatre vues, chacune visible à sa taille
      for (const k of ['moments', 'contraintes', 'elevation']) {
        await g.click(`#vues [data-vue="${k}"]`);
        await g.waitForTimeout(250);
        const tl = await g.evaluate(() => { const d = [...document.querySelectorAll('.view.on .draw')].find((e) => e.checkVisibility()); const svg = d && d.querySelector(':scope > svg'); if (!svg) return null; const r = svg.getBoundingClientRect(); return { l: Math.round(r.width), t: Math.round(r.height), textes: [...svg.querySelectorAll('text')].filter((x) => x.getBoundingClientRect().height > 0).length }; });
        verif(`cornière : la vue « ${k} » est un dessin visible à sa taille, avec ses textes`, tl && tl.l > 400 && tl.t > 300 && tl.textes > 10, JSON.stringify(tl));
        await g.screenshot({ path: path.join(OUT, `site_corniere_vue_${k}.png`) });
      }
      await g.click('#vues [data-vue="coupe"]');
      await g.waitForTimeout(200);
      // un appui sur l'ancrage du dessin (pièce Y) : la rubrique Ancrage (fermée) s'ouvre, la ligne Y s'éclaire, la pièce aussi
      const avantY = await g.$eval('#donnees .sec[data-sec="an"]', (x) => x.classList.contains('open'));
      await appuyer('Y');
      const selY = await g.evaluate(() => ({ ouverte: document.querySelector('#donnees .sec[data-sec="an"]').classList.contains('open'),
        cible: !!document.querySelector('#donnees [data-cible="Y"].et-cible'), piece: !!document.querySelector('.view.on .pc[data-sel="Y"].et-sel'),
        vue: !!document.querySelector('#donnees [data-cible="Y"]') && document.querySelector('#donnees [data-cible="Y"]').checkVisibility() }));
      verif('cornière : un appui sur l\'ancrage du dessin ouvre la rubrique Ancrage (fermée avant) et éclaire la ligne Y des données et la pièce du dessin',
        !avantY && selY.ouverte && selY.cible && selY.piece && selY.vue, JSON.stringify({ avantY, selY }));
      await g.screenshot({ path: path.join(OUT, 'site_corniere_selection.png') });
      await g.keyboard.press('Escape');
      await g.waitForTimeout(100);
      // la saisie dx = 0 : la charge à X seule, le taux baisse ; puis dx = 10 (le défaut du § 9.4) le remonte
      await ouvrirRub('ch');
      await saisir('input[data-chemin="dx"]', '0');
      const t1 = await taux();
      await saisir('input[data-chemin="dx"]', '10');
      const t2 = await taux();
      verif('cornière : dx = 0 fait baisser le taux (plus d\'enveloppe sur la position de la charge), dx = 10 le rend', t1 !== null && t1 < t0 - 5 && t2 === t0, `${t0} → ${t1} → ${t2}`);
      // une saisie refusée : X = 10 (la charge dans l'angle) — le toast d'erreur, le champ rend 75
      await g.fill('input[data-chemin="X"]', '10');
      await g.press('input[data-chemin="X"]', 'Enter');
      await tranquille();
      await g.waitForTimeout(250);
      const refus = await lireToast();
      const xApres = await g.inputValue('input[data-chemin="X"]');
      verif('cornière : X = 10 est refusé par le moteur (« dans l\'angle »), le toast le dit, le champ rend 75', refus.vu && refus.erreur && /angle/.test(refus.texte) && xApres === '75', JSON.stringify({ refus, xApres }));
      await g.screenshot({ path: path.join(OUT, 'site_corniere_refus.png') });
      // ---- révision § 9.7 : le volet « Détails » de la fiche du catalogue — replié par défaut, il s'ouvre, survit au calcul qui
      // suit une saisie (le cadre est refait : js/etabli.js garde l'état), se referme
      await ouvrirRub('co');
      const volet = () => g.evaluate(() => { const d = document.querySelector('#donnees details.et-volet[data-volet="fiche"]'); const f = d && d.querySelector('.facts');
        return d ? { present: true, ouvert: d.open, fiche: !!f && f.checkVisibility(), sommaire: (d.querySelector('summary') || {}).textContent || '' } : { present: false }; });
      const v0 = await volet();
      await g.click('#donnees details.et-volet[data-volet="fiche"] > summary');
      await g.waitForTimeout(150);
      const v1o = await volet();
      // (UI1, 13/11/2026 : une seule rubrique ouverte — dy est dans « Ancrage » : on l'ouvre pour la saisie, puis on revient
      //  à « Cornière » lire le volet ; le harnais suit, il saisissait dans une rubrique restée ouverte)
      await ouvrirRub('an');
      await saisir('input[data-chemin="dy"]', '6');
      await ouvrirRub('co');
      const v2 = await volet();
      await g.click('#donnees details.et-volet[data-volet="fiche"] > summary');
      await g.waitForTimeout(150);
      const v3 = await volet();
      verif('cornière : le volet « Détails » (fiche du catalogue) est replié par défaut, s\'ouvre au clic (la fiche se voit), reste ouvert après une saisie, se referme',
        v0.present && !v0.ouvert && !v0.fiche && /Détails/.test(v0.sommaire) && /26,64/.test(v0.sommaire) && v1o.ouvert && v1o.fiche && v2.ouvert && v2.fiche && !v3.ouvert && !v3.fiche,
        JSON.stringify({ v0, v1o, v2, v3 }));
      await ouvrirRub('an');
      await saisir('input[data-chemin="dy"]', '5');
      // ---- § 9.5 : la bascule ELS → ELU — la limite passe de 236,7 à 355 N/mm², coef et R_ELU disparaissent, le taux change ; l'ELS les rend
      const champs = () => g.evaluate(() => ({ coef: document.querySelectorAll('#donnees input[data-chemin="coef"]').length, relu: document.querySelectorAll('#donnees input[data-chemin="R_ELU"]').length,
        libelleR: (document.querySelector('#donnees [data-cible="R"] label span') || {}).textContent || '' }));
      const chELS = await champs();
      await ouvrirRub('hy');
      await g.click('#donnees [data-chemin="etat_limite"][data-valeur="ELU"]');
      await tranquille();
      await g.waitForTimeout(200);
      const limU = await limite(), chELU = await champs(), tU = await taux();
      const resU = await g.evaluate(() => document.getElementById('resultat').textContent);
      verif('cornière ELU : la limite affichée passe de 236,7 à 355 N/mm² (fy/γM0), σadm n\'apparaît plus, le taux baisse sous la même R, coef et R_ELU sont masqués, R se nomme « R (ELU) »',
        /355/.test(limU) && !/236,7/.test(limU) && !/σadm/.test(resU) && /γM0/.test(resU) && tU !== null && tU < t0 - 10 && chELS.coef === 1 && chELS.relu === 1 && chELS.libelleR === 'R (ELS)'
        && chELU.coef === 0 && chELU.relu === 0 && chELU.libelleR === 'R (ELU)', JSON.stringify({ limU, tU, t0, chELS, chELU }));
      const ancU = await g.$$eval('#resultat .et-bloc[data-theme="1"] .el .l1 b', (e) => e.map((x) => x.textContent));
      verif('cornière ELU : le bloc Ancrages n\'a que N et V à l\'ELU (R saisie à l\'ELU), puis les positions', ancU.slice(0, 3).join() === 'Traction N · ELU,Cisaillement V · ELU,Positions' && !ancU.some((t) => /ELS/.test(t)), ancU.join());
      await g.screenshot({ path: path.join(OUT, 'site_corniere_ELU_pc.png') });
      await g.click('#donnees [data-chemin="etat_limite"][data-valeur="ELS"]');
      await tranquille();
      await g.waitForTimeout(200);
      const chRetour = await champs();
      verif('cornière : le retour à l\'ELS rend coef, R_ELU et la limite 236,7', chRetour.coef === 1 && chRetour.relu === 1 && /236,7/.test(await limite()) && (await taux()) === t0, JSON.stringify(chRetour));
      // ---- § 9.3 : le support « poutre » — ses deux étendues apparaissent (150/150), les distances aux bords se lisent dans le bloc
      // Ancrages (60 et 230 mm pour Y = 85 ± 5), la coupe reste un dessin ; une étendue trop courte est refusée (toast, valeur rendue)
      await ouvrirRub('an');
      const avantP = await g.evaluate(() => document.querySelectorAll('#donnees input[data-chemin="support_haut"], #donnees input[data-chemin="support_bas"]').length);
      await g.click('#donnees [data-chemin="support"][data-valeur="poutre"]');
      await tranquille();
      await g.waitForTimeout(250);
      const poutre = await g.evaluate(() => {
        const vis = (e) => e && e.checkVisibility();
        const h = document.querySelector('#donnees input[data-chemin="support_haut"]'), b = document.querySelector('#donnees input[data-chemin="support_bas"]');
        const bords = [...document.querySelectorAll('#resultat .et-bloc[data-theme="1"] .el')].filter((x) => /Poutre · bord/.test(x.textContent)).map((x) => x.textContent.replace(/\s+/g, ' ').trim().slice(0, 90));
        const d = [...document.querySelectorAll('.view.on .draw')].find(vis); const svg = d && d.querySelector(':scope > svg'); const r = svg && svg.getBoundingClientRect();
        return { haut: vis(h) ? h.value : null, bas: vis(b) ? b.value : null, bords, svg: r ? [Math.round(r.width), Math.round(r.height), svg.querySelectorAll('text').length] : null };
      });
      verif('cornière poutre : les deux étendues (150 / 150 mm) apparaissent dans la rubrique Ancrage (absentes pour un voile), les distances aux bords (60 et 230 mm) se lisent dans le bloc Ancrages, la coupe reste un dessin à sa taille',
        avantP === 0 && poutre.haut === '150' && poutre.bas === '150' && poutre.bords.length === 2 && /60,0 mm/.test(poutre.bords[0]) && /230,0 mm/.test(poutre.bords[1])
        && poutre.svg && poutre.svg[0] > 400 && poutre.svg[2] > 10, JSON.stringify(poutre));
      await g.screenshot({ path: path.join(OUT, 'site_corniere_poutre_pc.png') });
      await g.fill('input[data-chemin="support_haut"]', '90');
      await g.press('input[data-chemin="support_haut"]', 'Enter');
      await tranquille();
      await g.waitForTimeout(250);
      const refusP = await lireToast();
      const hautApres = await g.inputValue('input[data-chemin="support_haut"]');
      verif('cornière poutre : 90 mm au-dessus est refusé (« l\'ancrage sort de la poutre par le haut »), le toast le dit, le champ rend 150', refusP.vu && refusP.erreur && /sort de la poutre/.test(refusP.texte) && hautApres === '150', JSON.stringify({ refusP, hautApres }));
      await g.click('#donnees [data-chemin="support"][data-valeur="voile"]');
      await tranquille();
      // ---- § 9.2 : un entraxe saisi se lit dans les positions (e₁ · s · z) ; vidé, il redevient L/n
      const positions = () => g.$$eval('#resultat .et-bloc[data-theme="1"] .el', (e) => (e.find((x) => /^Positions/.test(x.textContent.trim())) || {}).textContent || '');
      await saisir('input[data-chemin="entraxe"]', '80');
      const posS = await positions();
      await saisir('input[data-chemin="entraxe"]', '');
      const posA = await positions();
      verif('cornière : l\'entraxe saisi (80) se lit dans les positions — e₁ = 70 · s = 80 (saisi) · z = 70 · 150 · 230 — et l\'état « entraxe 80 » ; vidé, « s = 100 (L/n) », z = 50 · 150 · 250',
        /e₁ = 70 · s = 80 \(saisi\) · z = 70 · 150 · 230/.test(posS) && /entraxe 80/.test(posS) && /s = 100 \(L\/n\) · z = 50 · 150 · 250/.test(posA), JSON.stringify({ posS: posS.slice(0, 120), posA: posA.slice(0, 120) }));
      // ---- § 9.7 : la saisie libre montre A, B, t, r directement (rien ne les cache, pas de volet)
      await ouvrirRub('co');
      await g.click('#donnees [data-chemin="standard"][data-valeur="saisie"]');
      await tranquille();
      await g.waitForTimeout(200);
      const libre = await g.evaluate(() => ({ champs: ['A', 'B', 't', 'r'].map((k) => { const e = document.querySelector(`#donnees input[data-chemin="${k}"]`); return e && e.checkVisibility() ? e.value : null; }),
        volet: document.querySelectorAll('#donnees details.et-volet').length }));
      verif('cornière saisie libre : A, B, t, r (120, 120, 15, 13 : la cornière affichée) sont des champs visibles, sans volet', libre.champs.join() === '120,120,15,13' && libre.volet === 0, JSON.stringify(libre));
      await g.screenshot({ path: path.join(OUT, 'site_corniere_saisie_libre_pc.png') });
      await g.click('#donnees [data-chemin="standard"][data-valeur="catalogue"]');
      await tranquille();
      // le sélecteur de la ligne « Cornière » : 233 lignes par masse, ✓ la retenue, ★ l'optimale, les grises hors domaine, les rouges
      await g.click('#resultat .prof[data-pk="corniere"]');
      await g.waitForSelector('.flyout.on.picker .pk-row', { timeout: 60000 });
      await g.waitForTimeout(300);
      const pk = await g.evaluate(() => ({ n: document.querySelectorAll('.flyout.on.picker .pk-row').length, cur: (document.querySelector('.flyout.on.picker .pk-row.cur .nm') || {}).textContent,
        opt: (document.querySelector('.flyout.on.picker .pk-row.opt .nm') || {}).textContent, hors: document.querySelectorAll('.flyout.on.picker .pk-row .chip.c').length,
        rouges: document.querySelectorAll('.flyout.on.picker .pk-row .chip.r').length, vu: document.querySelector('.flyout.on.picker .pk-row.cur').checkVisibility() }));
      verif('cornière : le sélecteur ouvre les 233 cornières par masse — ✓ L 120×120×15, ★ une optimale, des grises « hors domaine », des rouges qui ne tiennent pas, la retenue à l\'écran',
        pk.n === 233 && pk.cur === 'L 120×120×15' && !!pk.opt && pk.hors > 50 && pk.rouges > 10 && pk.vu, JSON.stringify(pk));
      await g.screenshot({ path: path.join(OUT, 'site_corniere_selecteur.png') });
      await g.click('.flyout.on.picker .pk-row.opt');
      await tranquille();
      await g.waitForTimeout(200);
      // la désignation des données est désormais un MENU DÉROULANT des 233 cornières (remarque de l'ingénieur du 10/11 au soir) :
      // l'option sélectionnée porte la désignation retenue
      const menuProfil = () => g.$eval('select[data-chemin="profil"]', (s) => ({ n: s.options.length, groupes: s.querySelectorAll('optgroup').length, choisi: s.options[s.selectedIndex].textContent.trim(), valeur: s.value }));
      const mp = await menuProfil();
      verif(`cornière : choisir l'optimale (${pk.opt}) la retient — le menu des données (233 cornières, deux familles) et la ligne Cornière la disent`,
        mp.n === 233 && mp.groupes === 2 && mp.choisi === pk.opt && (await g.textContent('#resultat .prof[data-pk="corniere"] span')).trim() === pk.opt, JSON.stringify(mp));
      await ouvrirRub('co');
      await g.selectOption('select[data-chemin="profil"]', 'L 120x120x15');
      await tranquille();
      await g.waitForTimeout(200);
      // le mode équilibre : le taux change, la coupe dessine le pivot y_c et u_V (plus le jeu du classeur)
      await ouvrirRub('hy');
      await g.click('#donnees [data-chemin="mode"][data-valeur="equilibre"]');
      await tranquille();
      await g.waitForTimeout(200);
      const tEq = await taux();
      const pEq = { yc: await piece('yc'), uV: await piece('uV'), jeu: await piece('jeu_ancrage') };
      verif('cornière A équilibre : le taux change, la coupe montre le pivot y_c et la ligne u_V, plus le jeu du classeur', tEq !== null && tEq !== t0 && pEq.yc && pEq.uV && !pEq.jeu, JSON.stringify({ t0, tEq, pEq }));
      await g.screenshot({ path: path.join(OUT, 'site_corniere_A_equilibre_pc.png') });
      await g.click('#donnees [data-chemin="mode"][data-valeur="historique"]');
      await tranquille();
      // la configuration B : la coupe se retourne — MESURÉ : la charge R passe au-dessus de l'ancrage (en A elle est en dessous),
      // le contact C (pièce yc) est au bas de la cornière ; le mode est verrouillé ; deux blocs, la section nette gouverne
      await ouvrirRub('co');
      const geoA = { R: await piece('R'), Y: await piece('Y'), prof: await piece('profil') };
      await g.click('#donnees [data-chemin="configuration"][data-valeur="B"]');
      await tranquille();
      await g.waitForTimeout(250);
      const geoB = { R: await piece('R'), Y: await piece('Y'), yc: await piece('yc'), prof: await piece('profil') };
      const modeLocked = await g.$eval('#donnees [data-chemin="mode"]', (x) => x.disabled);
      verif('cornière B : à l\'écran, la charge R passe au-dessus de l\'ancrage (A : au-dessous) et le contact C est au bas de la cornière (mesuré dans le SVG) ; le mode est verrouillé',
        geoA.R && geoA.Y && geoA.R.y > geoA.Y.y && geoB.R && geoB.Y && geoB.R.y < geoB.Y.y && geoB.yc && geoB.prof && geoB.yc.y > geoB.Y.y
        && geoB.yc.y > geoB.prof.y + geoB.prof.h * 0.3 && modeLocked, JSON.stringify({ geoA, geoB, modeLocked }));
      const tB = await taux(), gB = await gouv(), blocsB = await blocsVus();
      verif('cornière B : deux blocs (pas de comparaison), la section nette gouverne, non conforme (η > 100 %) sur la cornière neuve', blocsB.join() === 'Sections,Ancrages' && /Section nette/.test(gB) && tB > 100, JSON.stringify({ tB, gB, blocsB }));
      await g.screenshot({ path: path.join(OUT, 'site_corniere_B_pc.png') });
      await g.click('#donnees [data-chemin="configuration"][data-valeur="A"]');
      await tranquille();
      // une inégale choisie dans le menu, après avoir descendu l'ancrage : retenue, les segments de l'aile disent les longueurs
      await ouvrirRub('an');
      await saisir('input[data-chemin="Y"]', '65');
      await ouvrirRub('co');
      await g.selectOption('select[data-chemin="profil"]', 'L 150x100x12');
      await tranquille();
      await g.waitForTimeout(200);
      const des = (await menuProfil()).choisi;
      const ailes = await g.$$eval('#donnees [data-chemin="aile_horizontale"]', (x) => x.map((e) => e.textContent.trim()));
      verif('cornière inégale : « L 150×100×12 » choisie dans le menu (famille Ailes inégales), l\'aile horizontale en segments avec les longueurs réelles (A = 150 mm, B = 100 mm)',
        des === 'L 150×100×12' && ailes.join() === 'A = 150 mm,B = 100 mm', JSON.stringify({ des, ailes }));
      await g.screenshot({ path: path.join(OUT, 'site_corniere_inegale_pc.png') });
      // une note du module d'avant (version 1, modèle lame) semée dans ce navigateur : elle se rouvre, l'avis est dit une fois
      await g.evaluate(() => { const k = 'stab.notes.v1', notes = JSON.parse(localStorage.getItem(k) || '{}'), t = Date.now();
        notes['ancienne-corniere'] = { id: 'ancienne-corniere', module: 'corniere', nom: 'Ancienne note cornières', chantier: 'Réalex', dossier: '', indice: 'A', cree: t, modifie: t,
          etat: { version: 1, actif: 0, cornieres: [{ nom: 'Cornière de rive', standard: true, profil: 'L 100x100x10', charge: 'lineaire', V: 5, L: 1, e: 2.3, gamma_ELU: 1.35, s: 60, bord: 5, sig_lim_ELS: 156.7, tau_lim_ELS: 0.8, sig_lim_ELU: 235 }] },
          resume: null, vignette: '' };
        localStorage.setItem(k, JSON.stringify(notes)); });
      await pretG({ apres: await ouvrir(g, `${BASE}/corniere?note=ancienne-corniere`) });
      await tranquille();
      await g.waitForTimeout(200);
      const v1 = await g.evaluate(() => ({ avis: [...document.querySelectorAll('#resultat .msg')].map((m) => m.textContent).filter((t) => /modèle lame/.test(t)).length,
        nom: (document.querySelector('.panel.left .phead .et-elt input.et-elt-nom') || {}).value,
        profil: ((s) => s && s.options[s.selectedIndex] ? s.options[s.selectedIndex].textContent.trim() : null)(document.querySelector('select[data-chemin="profil"]')) }));
      v1.erreur = !!(await echecEcran(g));
      verif('cornière : une note du module d\'avant (modèle lame) se rouvre — le nom et la cornière gardés, l\'avis « modèle lame » dit une fois dans le résultat',
        !v1.erreur && v1.avis === 1 && v1.nom === 'Cornière de rive' && v1.profil === 'L 100×100×10', JSON.stringify(v1));
      await g.screenshot({ path: path.join(OUT, 'site_corniere_v1.png') });
      // ressaisir la charge fait tomber l'avertissement
      await ouvrirRub('ch');
      await saisir('input[data-chemin="R"]', '20');
      const encore = await g.evaluate(() => [...document.querySelectorAll('#resultat .msg')].map((m) => m.textContent).filter((t) => /modèle lame/.test(t)).length);
      verif('cornière : la charge ressaisie, l\'avertissement « modèle lame » disparaît', encore === 0, `${encore}`);
      verif('cornière : aucune erreur JavaScript', !g.erreurs.length, g.erreurs.join(' | ').slice(0, 300));
    } catch (e) { verif('cornière : le parcours va au bout', false, String(e.message).split('\n')[0]); }
    await c.close();
    // les trois formats, A, B et A en équilibre : rien ne déborde, aucun nom coupé (les titres des blocs du résultat aussi : un
    // état d'en-tête trop long les réduit à rien), les cibles à 44 px au doigt (tablette, téléphone), les champs en 16 px au
    // téléphone ; une capture de chaque (au téléphone : les trois onglets)
    for (const [fmt, w, h, tel] of [['pc', 1440, 900, false], ['tab1024', 1024, 768, false], ['iphone13', 390, 844, true]]) {
      const cx = await b.newContext({ viewport: { width: w, height: h }, deviceScaleFactor: 2, isMobile: tel, hasTouch: tel });
      const pg = await cx.newPage();
      pg.erreurs = [];
      pg.on('pageerror', (e) => pg.erreurs.push(e.message));
      pg.on('console', (m) => { if (m.type() === 'error') pg.erreurs.push(m.text().slice(0, 300)); });
      const pretP = (o) => pretEcran(pg, o);
      const calmeP = () => pg.waitForFunction(() => !document.querySelector('.calcule.on'), null, { timeout: 60000 });
      const etat = () => pg.evaluate((tel) => {
        const vis = (e) => e.checkVisibility({ visibilityProperty: true, opacityProperty: true });
        const large = (e) => { const r = document.createRange(); r.selectNodeContents(e); return r.getBoundingClientRect().width; };
        const coupes = [...document.querySelectorAll('.prof > span:not(.leger), .el .l1 b, #resultat .et-bloc-t .n, .row > label > span:not(.sym), .row2 > label > span, .row2.et-cibles > .et-piece > label > span, .rows .seg.full button, .mtabs button')]
          .filter(vis).filter((e) => e.scrollWidth > e.clientWidth + 1 || large(e) > e.getBoundingClientRect().width + 0.01).map((e) => e.textContent.trim().slice(0, 40));
        const petites = [];
        if (tel || innerWidth < 1200) {
          document.querySelectorAll('#donnees .sec:not(.open) > .sechd').forEach((x) => x.click());
          for (const e of document.querySelectorAll('.top button, .top .btn, .mtop button, .mtabs button, .ctool button, .phead button, #donnees button, #resultat button, #resultat .el, .mbar .btn')) {
            if (!vis(e)) continue;
            const r = e.getBoundingClientRect();
            if (r.width >= 1 && Math.min(r.width, r.height) < 43.5) petites.push(`${(e.className || e.tagName).toString().split(' ')[0]} « ${(e.textContent || e.title || '').trim().slice(0, 16)} » ${Math.round(r.width)}×${Math.round(r.height)}`);
          }
        }
        const petits = tel ? [...document.querySelectorAll('#donnees input:not([type=checkbox]), #donnees select, .panel.left .phead input')].filter(vis)
          .filter((e) => parseFloat(getComputedStyle(e).fontSize) < 16).map((e) => `${e.dataset.chemin} ${getComputedStyle(e).fontSize}`) : [];
        return { deborde: document.documentElement.scrollWidth > innerWidth, coupes, petites, petits };
      }, tel);
      // (révision § 9 : l'ELU — coef et R_ELU masqués, fy/γM0 partout — et la poutre — deux champs de plus, deux informations de plus)
      for (const cfg of ['A', 'B', 'A-equilibre', 'ELU', 'poutre']) {
        try {
          await pretP({ apres: await ouvrir(pg, `${BASE}/corniere?${new URLSearchParams({ nom: `Cornière ${cfg}`, chantier: 'Formats' })}`) });
          await calmeP();
          if (cfg === 'B') {
            if (tel) await pg.click('.mtabs [data-onglet="donnees"]');
            if (!(await pg.$eval('#donnees .sec[data-sec="co"]', (x) => x.classList.contains('open')))) await pg.click('#donnees .sec[data-sec="co"] > .sechd');
            await pg.click('#donnees [data-chemin="configuration"][data-valeur="B"]');
            await calmeP();
            await pg.waitForTimeout(200);
          } else if (cfg === 'ELU') {
            if (tel) await pg.click('.mtabs [data-onglet="donnees"]');
            if (!(await pg.$eval('#donnees .sec[data-sec="hy"]', (x) => x.classList.contains('open')))) await pg.click('#donnees .sec[data-sec="hy"] > .sechd');
            await pg.click('#donnees [data-chemin="etat_limite"][data-valeur="ELU"]');
            await calmeP();
            await pg.waitForTimeout(200);
          } else if (cfg === 'poutre') {
            if (tel) await pg.click('.mtabs [data-onglet="donnees"]');
            if (!(await pg.$eval('#donnees .sec[data-sec="an"]', (x) => x.classList.contains('open')))) await pg.click('#donnees .sec[data-sec="an"] > .sechd');
            await pg.click('#donnees [data-chemin="support"][data-valeur="poutre"]');
            await calmeP();
            await pg.waitForTimeout(200);
          } else if (cfg === 'A-equilibre') {
            // le mode équilibre : le bloc Comparaison nomme alors l'AUTRE mode, le plus long des deux
            if (tel) await pg.click('.mtabs [data-onglet="donnees"]');
            if (!(await pg.$eval('#donnees .sec[data-sec="hy"]', (x) => x.classList.contains('open')))) await pg.click('#donnees .sec[data-sec="hy"] > .sechd');
            await pg.click('#donnees [data-chemin="mode"][data-valeur="equilibre"]');
            await calmeP();
            await pg.waitForTimeout(200);
          }
          const onglets = tel ? ['donnees', 'dessin', 'resultat'] : [''];
          for (const o of onglets) {
            if (o) { await pg.click(`.mtabs [data-onglet="${o}"]`); await pg.waitForTimeout(250); }
            const m = await etat();
            verif(`cornière ${cfg} · ${fmt}${o ? ' · ' + o : ''} : rien ne déborde, aucun nom coupé${tel || w < 1200 ? ', chaque bouton vu à 44 px au doigt' : ''}${tel ? ', chaque champ en 16 px' : ''}`,
              !m.deborde && !m.coupes.length && !m.petites.length && !m.petits.length, JSON.stringify(m).slice(0, 400));
            await pg.screenshot({ path: path.join(OUT, `site_corniere_${cfg}_${fmt}${o ? '_' + o : ''}.png`) });
          }
          if (tel) {
            // la coupe se voit au téléphone : la toile offre 300 px de large au dessin, son texte se lit
            await pg.click('.mtabs [data-onglet="dessin"]');
            await pg.waitForTimeout(250);
            const tl = await pg.evaluate(() => { const d = [...document.querySelectorAll('.view.on .draw')].find((e) => e.checkVisibility()); const svg = d && d.querySelector(':scope > svg'); if (!svg) return null;
              const t = [...svg.querySelectorAll('text')].map((x) => x.getBoundingClientRect().height).filter((x) => x > 0).sort((a, b) => a - b);
              return { l: Math.round(d.getBoundingClientRect().width), texte: t.length ? Math.round(t[Math.floor(t.length / 2)] * 10) / 10 : null }; });
            verif(`cornière ${cfg} · iphone13 : la coupe a 300 px de large au moins et un texte lisible (≥ 6 px)`, tl && tl.l >= 300 && tl.texte >= 6, JSON.stringify(tl));
          }
        } catch (e) { verif(`cornière ${cfg} · ${fmt} : le parcours va au bout`, false, String(e.message).split('\n')[0]); }
      }
      verif(`cornière · ${fmt} : aucune erreur JavaScript`, !pg.erreurs.length, pg.erreurs.join(' | ').slice(0, 300));
      await cx.close();
    }
  }

  // ---------------------------------------------------------------- les BARRES EN ACIER (« Choix de profilé », lots 6 et 4 du 14/11/2026)
  // L'écran des barres (api_web/profil*.py, dessin_barre.py ; docs/acier/BARRES_ACIER.md § 9) : à gauche cinq rubriques
  // (Barre, Charges — ou Efforts —, Maintiens et flambement, Appuis, Méthodes), au centre la barre, sa section et ses
  // taux, à droite UN VERDICT PAR MÉTHODE, puis un bloc par méthode et le bloc de l'ÂME (EN 1993-1-5 : une ligne par appui
  // et par charge ponctuelle, avec sa décision — sans raidisseur, ou la paire de plats). Le contrôle commun
  // (« module:profil », « formats:profil ») ouvre la barre neuve ; ici, les GESTES de l'ingénieur, l'un après l'autre, sur
  // la même note :
  //  - la barre neuve (IPE 300, 6 m, tenue à mi-portée) : deux verdicts — méthode ELS 88 %, Eurocode 3 58 % — ; la barre
  //    DESSINÉE, visible à sa taille, chacun de ses textes dans le dessin ; chaque verdict ouvre SA fenêtre de calcul (les
  //    nombres du verdict s'y retrouvent), « Tout le calcul » celle de la méthode ; les trois vues ;
  //  - (lot B) le bloc ELS : la méthode ELS vérifie le DÉVERSEMENT des classeurs par défaut — sa ligne « Déversement »
  //    (88 %, celle qui gouverne) ouvre son calcul, et la correction du classeur y est dite ;
  //  - le bloc de l'âme de la barre neuve (lot B : s_s et c ne sont plus supposés ; non saisis, ils sont pris à leur borne
  //    0) : « Bloqué » (lot C, C0c : « À vérifier » avant), une ligne par appui « décision impossible : s_s à saisir » (157 % à la borne), la ligne
  //    « Âme » sous les verdicts le dit ; chaque ligne ouvre la fenêtre du LIEU ;
  //  - puis trente gestes : une charge saisie, une ponctuelle ajoutée, déplacée, retirée ; la charge permanente baissée à
  //    2 kN/m (l'âme tient À LA BORNE : « sans raidisseur (s_s = 0, c = 0 : borne prudente) ») puis rendue ; le maintien
  //    retiré (la méthode ELS REFUSE la barre, l'Eurocode 3 aussi — lot A : couple (0,2 ; 1,0) de l'ANB:2018) puis remis ;
  //    L'ÂME — la longueur d'appui des appuis (100 mm : « Sans raidisseur · 22 % », c non saisi pris à 0, « borne
  //    prudente »), une charge de 150 kN posée près de l'appui (l'appui A demande 2 plats 70 × 10 mm, dessinés sur la
  //    barre ; à la charge, s_s et le maintien de la semelle haute manquent : la décision est IMPOSSIBLE, la ligne « Âme »
  //    le dit), sa longueur d'appui saisie (il ne manque plus que le maintien), les appuis « par l'âme » (leurs
  //    lignes disparaissent) ; la poutre continue de trois travées (quatre appuis
  //    dessinés) ; les méthodes (« ELS » ne laisse qu'un verdict et qu'un bloc) ; un profilé choisi dans le
  //    sélecteur (✓ le retenu, ★ le plus léger qui tient, triés par masse) ; deux saisies refusées — par la page (une
  //    portée hors des bornes du champ : le refus dit la borne, le champ rougit) et par le moteur (une charge qui sort
  //    de la barre : son mot, la valeur rendue) ; les efforts imposés (la rubrique Efforts remplace Charges, la vue de
  //    la barre s'efface) et le retour à la barre chargée, qui retrouve ses charges.
  // LE TÉMOIN : les mêmes gestes sont rejoués, hors du navigateur, par le moteur du dépôt (CPython, api_web.routeur) ; après
  // CHAQUE geste, le texte de la colonne des résultats, les textes du dessin de la barre et la liste des vues sont ceux du
  // témoin — un bouton qui enverrait un autre champ, un paquet du moteur en retard sur le dépôt, un nombre que Pyodide
  // calculerait autrement : chacun se voit ici.
  // Puis les trois formats — PC 1440, tablette 1024 × 768, iPhone 13 — pour trois barres plus chargées que la neuve (une
  // ponctuelle ; trois travées, trois cas de charge ; des efforts imposés) : rien ne déborde, aucun nom coupé, chaque
  // valeur saisie se lit en entier dans son champ, les cibles à 44 px au doigt, les champs en 16 px au téléphone, le
  // dessin à 300 px de large au moins au téléphone ; la ligne « Âme », dès qu'elle paraît, se lit en entier (lot B).
  // (lot C, C6) LE PRS, au PC, dans une note neuve : la barre devient un PRS-B (brief 11.8), saisi champ par champ ; bords non
  // saisis, la méthode ELS « Bloqué » (puce jamais verte) ; la vue « Section » est le croquis coté (G et C, sa taille LUE) ;
  // bords saisis, l'ELS a son taux ; « Enregistrer dans la bibliothèque » (le carnet du module, dans ce navigateur), la page
  // RECHARGÉE, le PRS est dans la bibliothèque (le sélecteur d'un PRS, sans ★). Aux trois formats, la barre « prs » (PRS-B
  // saisi, bords vides) : rien de coupé, 16 px et 44 px au doigt, l'ELS « Bloqué » non vert, la vue Section à sa taille.
  // Le témoin joint la bibliothèque à ses requêtes, comme l'écran (« carnet »).
  // (lot C, C4) LES RÉSULTATS : le taux d'une méthode écrit une fois, au verdict (l'en-tête des blocs dit le mot) ; la ligne
  // « 1 correction des classeurs » ouvre les écarts avec les classeurs du bureau (brief § 6.7) ; aux trois formats, la fenêtre du
  // lieu raidi s'ouvre sur le tableau avant/après (§ 15.4, lu à 390 px) ; la barre « niveaux » (continue, une charge suspendue à la
  // semelle basse, le maintien sur la semelle basse) : les signes de niveau dessinés et leur légende en mots.
  // Les captures : site_barres_*.png.
  //   filtre « barres » ; « module:profil » le rejoue aussi (après le contrôle commun).
  if (!FILTRE || FILTRE === 'barres' || FILTRE === 'module:profil') {
    const cpB = require('child_process');
    const fsB = require('fs');
    const PYB = process.env.PYTHON || (fsB.existsSync('/usr/bin/python3.12') ? '/usr/bin/python3.12' : 'python3');
    await p.goto(`${BASE}/`);
    const PAGE_B = (await p.evaluate(async () => (await import('./js/modules.js')).MODULES)).profil.page;
    // les gestes : [ce qu'on fait, la rubrique à ouvrir, le chemin du champ ou du bouton, la valeur, le geste, ce qu'on y regarde]
    const GESTES = [
      ['la charge permanente passe de 5 à 12 kN/m', 'ch', 'cas/0/charges/0/v', '12', 'champ', 'charge'],
      ['une charge ponctuelle ajoutée au cas Q', 'ch', 'cas/1/charges/+', 'P', 'clic', 'ponctuelle'],
      ['la charge ponctuelle déplacée à 2 m', 'ch', 'cas/1/charges/1/a', '2', 'champ', ''],
      ['la charge ponctuelle retirée', 'ch', 'cas/1/charges/1/-', '1', 'clic', 'sans_ponctuelle'],
      ['la charge permanente rendue à 5 kN/m', 'ch', 'cas/0/charges/0/v', '5', 'champ', 'neuve'],
      // (lot B, B4 c33eb5f : s_s et c non saisis, pris à leur borne 0) une charge plus faible : à la borne, l'âme TIENT
      ['la charge permanente baissée à 2 kN/m (s_s et c des appuis toujours non saisis)', 'ch', 'cas/0/charges/0/v', '2', 'champ', 'borne'],
      ['la charge permanente rendue à 5 kN/m', 'ch', 'cas/0/charges/0/v', '5', 'champ', 'neuve'],
      ['le maintien de mi-portée retiré', 'mt', 'maintiens/0/-', '1', 'clic', 'sans_maintien'],
      ['un maintien remis (le moteur le pose à mi-portée)', 'mt', 'maintiens/+', '1', 'clic', 'neuve'],
      // l'âme et ses raidisseurs (lot 4)
      ['la longueur d\'appui des appuis : 100 mm', 'ap', 'appuis/ss', '100', 'champ', 'appui_100'],
      ['une charge ponctuelle ajoutée au cas G', 'ch', 'cas/0/charges/+', 'P', 'clic', ''],
      ['la charge ponctuelle portée à 150 kN', 'ch', 'cas/0/charges/1/v', '150', 'champ', ''],
      ['la charge ponctuelle posée à 0,5 m de l\'appui', 'ch', 'cas/0/charges/1/a', '0,5', 'champ', 'raidisseur'],
      ['sa longueur d\'appui saisie : 100 mm', 'ch', 'cas/0/charges/1/ss', '100', 'champ', 'sans_raidisseur'],
      ['les appuis « par l\'âme »', 'ap', 'appuis/mode', 'ame', 'clic', 'par_ame'],
      ['les appuis de nouveau posés', 'ap', 'appuis/mode', 'poses', 'clic', ''],
      ['la charge ponctuelle du cas G retirée', 'ch', 'cas/0/charges/1/-', '1', 'clic', 'neuve'],
      ['la poutre devient continue (deux travées)', 'ba', 'modele', 'continue', 'menu', ''],
      ['une troisième travée', 'ba', 'travees/+', '1', 'clic', 'continue'],
      ['retour à deux appuis', 'ba', 'modele', 'appuis', 'menu', ''],
      // (lot C, C0d — le harnais suit : le segment choisit ce que la NOTE imprime, etat « impression » ; l'écran garde les deux)
      ['la note n\'imprime que la méthode ELS', 'me', 'impression', 'historique', 'clic', 'historique'],
      ['la note n\'imprime que l\'Eurocode 3', 'me', 'impression', 'ec3', 'clic', 'ec3'],
      ['la note imprime les deux méthodes', 'me', 'impression', 'deux', 'clic', ''],
      ['le profilé IPE 330 choisi dans le sélecteur', '', 'profil', 'IPE 330', 'choisir', 'selecteur'],
      ['une portée de 80 m, refusée par la page', 'ba', 'travees/0', '80', 'champ', 'refus'],
      ['une charge qui sort de la barre (de 0 à 9 m), refusée par le moteur', 'ch', 'cas/0/charges/0/b', '9', 'champ', 'refus_moteur'],
      ['les efforts imposés', 'ba', 'mode', 'efforts', 'clic', 'efforts'],
      ['un moment de calcul de 60 kN·m', 'ef', 'efforts/elu/My', '60', 'champ', ''],
      ['un moment de service de 42 kN·m', 'ef', 'efforts/service/My', '42', 'champ', 'efforts_calcules'],
      ['retour à la barre chargée', 'ba', 'mode', 'chargee', 'clic', 'retour'],
      // (lot C, C0b) une console de 3 m comprimée (N = 50 kN) : l'Eurocode 3 ne couvre pas N + M en console — sa puce n'est pas verte
      ['la barre devient une console', 'ba', 'modele', 'console', 'menu', ''],
      ['sa portée : 3 m', 'ba', 'travees/0', '3', 'champ', ''],
      ['le maintien retiré', 'mt', 'maintiens/0/-', '1', 'clic', ''],
      ['N = 50 kN de compression dans G', 'ch', 'cas/0/N', '50', 'champ', 'console'],
      // (lot C, C3) un geste par champ neuf de la saisie — la page dit ce que dit le témoin après chacun (aucun contrôle de résultat
      // ici : ceux-là sont à C4). La barre redevient d'abord la barre neuve (deux appuis, 6 m, N = 0, tenue à mi-portée).
      ['la barre redevient « deux appuis »', 'ba', 'modele', 'appuis', 'menu', ''],
      ['sa portée : 6 m', 'ba', 'travees/0', '6', 'champ', ''],
      ['N de G rendu à 0', 'ch', 'cas/0/N', '0', 'champ', ''],
      ['un maintien remis à mi-portée', 'mt', 'maintiens/+', '1', 'clic', ''],
      ['ELS : C_d = 1,2', 'me', 'historique/Cd', '1,2', 'champ', ''],
      ['ELS : déversement du fascicule p. 19', 'me', 'historique/variante', 'fascicule', 'clic', ''],
      ['ELS : déversement des classeurs', 'me', 'historique/variante', 'classeurs', 'clic', ''],
      ['ELS : C_d rendu à 1', 'me', 'historique/Cd', '1', 'champ', ''],
      ['ouvrage : autre', 'me', 'ouvrage', 'autre', 'clic', ''],
      ['ouvrage : bâtiment', 'me', 'ouvrage', 'batiment', 'clic', ''],
      ['combinaisons (6.10a) et (6.10b)', 'me', 'combinaisons/expression', '6.10ab', 'clic', ''],
      ['application géotechnique (ξ = 1)', 'me', 'combinaisons/geotechnique', 'true', 'case', ''],
      ['combinaisons (6.10)', 'me', 'combinaisons/expression', '6.10', 'clic', ''],
      ['γ_M0 = 1,05 (la ligne de n_pl paraît)', 'me', 'parametres/gamma_M0', '1,05', 'champ', ''],
      ['γ_M0 = 1', 'me', 'parametres/gamma_M0', '1', 'champ', ''],
      ['un cas de charge de plus (Q2)', 'ch', 'cas/+', '1', 'clic', ''],
      ['Q2 : la neige', 'ch', 'cas/2/nature', 'neige', 'menu', ''],
      ['Q déclaré de courte durée', 'ch', 'cas/1/courte_duree', 'true', 'case', ''],
      ['la règle de courte durée désactivée', 'me', 'combinaisons/regle_courte_duree', 'false', 'case', ''],
      ['la règle de courte durée rétablie', 'me', 'combinaisons/regle_courte_duree', 'true', 'case', ''],
      ['Q2 : une action d\'exécution (ψ₀ à saisir)', 'ch', 'cas/2/nature', 'execution', 'menu', ''],
      ['son ψ₀ : 1', 'ch', 'cas/2/psi0', '1', 'champ', ''],
      ['le cas Q2 retiré', 'ch', 'cas/2/-', '1', 'clic', ''],
      ['la charge de G sous la semelle basse (▼)', 'ch', 'cas/0/charges/0/niveau', 'bas', 'clic', ''],
      ['la charge de G rendue au niveau par défaut (▲)', 'ch', 'cas/0/charges/0/niveau', 'haut', 'clic', ''],
      ['niveau par défaut : centre', 'ch', 'niveau', 'centre', 'clic', ''],
      ['niveau par défaut : semelle haute', 'ch', 'niveau', 'haut', 'clic', ''],
      ['N de G par tronçon', 'ch', 'cas/0/N_troncons', 'troncons', 'clic', ''],
      ['N = 40 kN jusqu\'à 3 m', 'ch', 'cas/0/N_troncons/0/N', '40', 'champ', ''],
      ['un tronçon de plus', 'ch', 'cas/0/N_troncons/+', '1', 'clic', ''],
      ['N de G constant', 'ch', 'cas/0/N_troncons', 'constant', 'clic', ''],
      ['une ponctuelle au cas G', 'ch', 'cas/0/charges/+', 'P', 'clic', ''],
      ['son entrée dans l\'âme : (b)', 'ch', 'cas/0/charges/1/introduction', 'b', 'clic', ''],
      ['la ponctuelle retirée', 'ch', 'cas/0/charges/1/-', '1', 'clic', ''],
      ['le maintien négligé dans M_cr', 'mt', 'maintiens/0/neglige', 'true', 'case', ''],
      ['le maintien compté dans M_cr', 'mt', 'maintiens/0/neglige', 'false', 'case', ''],
      ['5 maintiens réguliers', 'mt', 'maintiens/reguliers', '5', 'champ', ''],
      ['1 maintien régulier (à mi-portée)', 'mt', 'maintiens/reguliers', '1', 'champ', ''],
      ['un point vérifié', 'ba', 'points/+', '1', 'clic', ''],
      ['le point vérifié à 2 m', 'ba', 'points/0', '2', 'champ', ''],
      ['le point vérifié retiré', 'ba', 'points/0/-', '1', 'clic', ''],
      ['un débord droit de 1 m', 'ba', 'debords/1', '1', 'champ', ''],
      ['plus de débord', 'ba', 'debords/1', '0', 'champ', ''],
      ['la barre verticale', 'ba', 'position', 'verticale', 'clic', ''],
      ['la barre inclinée (45° écrits)', 'ba', 'position', 'inclinee', 'clic', ''],
      ['α = 30°', 'ba', 'angle', '30', 'champ', ''],
      ['la barre horizontale', 'ba', 'position', 'horizontale', 'clic', ''],
      ['l\'acier S460 (le menu des nuances)', 'ba', 'nuance', 'S460', 'menu', ''],
      ['sa norme produit : M/ML', 'ba', 'norme_produit', 'M', 'clic', ''],
      ['l\'acier S235', 'ba', 'nuance', 'S235', 'menu', ''],
      ['les appuis un par un', 'ap', 'appuis/detail', 'un_par_un', 'clic', ''],
      ['l\'appui A encastré en torsion', 'ap', 'appuis/detail/0/torsion', 'encastre', 'menu', ''],
      ['s_s de l\'appui B : 100 mm', 'ap', 'appuis/detail/1/ss', '100', 'champ', ''],
      ['les appuis identiques', 'ap', 'appuis/detail', 'identiques', 'clic', ''],
      ['contact d\'extrémité : non (appuis du type (c))', 'ap', 'appuis/contact', 'non', 'menu', ''],
      ['les efforts imposés', 'ba', 'mode', 'efforts', 'clic', ''],
      ['le poids propre dans P', 'ba', 'poids_propre_efforts/N', 'true', 'case', ''],
      ['le poids propre en flexion', 'ba', 'poids_propre_efforts/M', 'true', 'case', ''],
      ['retour à la barre chargée', 'ba', 'mode', 'chargee', 'clic', ''],
    ];
    // (lot C, C6) le PRS-B du brief (11.8), saisi dans une note neuve : sept champs, puis les bords, puis la bibliothèque
    const PRS_NOM = 'PRS 600x300x15x30x200x30';
    const GESTES_PRS = [
      ['la barre devient un PRS (les plats de l\'IPE 300)', 'ba', 'prs', 'prs', 'clic', 'prs'],
      ['semelle haute : b₁ = 300 mm', 'ba', 'prs/b1', '300', 'champ', ''],
      ['t₁ = 30 mm', 'ba', 'prs/t1', '30', 'champ', ''],
      ['âme : h_w = 540 mm', 'ba', 'prs/hw', '540', 'champ', ''],
      ['t_w = 15 mm', 'ba', 'prs/tw', '15', 'champ', ''],
      ['semelle basse : b₂ = 200 mm', 'ba', 'prs/b2', '200', 'champ', ''],
      ['t₂ = 30 mm', 'ba', 'prs/t2', '30', 'champ', ''],
      ['gorge a = 6 mm (PRS-B saisi, bords des semelles non saisis)', 'ba', 'prs/a', '6', 'champ', 'prs_bloque'],
      ['bords des semelles : oxycoupés', 'ba', 'prs/bords', 'oxycoupes', 'clic', 'prs_bords'],
      ['le PRS enregistré dans la bibliothèque', 'ba', 'carnet/garder', '1', 'clic', 'prs_garde'],
    ];
    const TEMOIN = [
      'import html, json, re, sys',
      'sys.path.insert(0, sys.argv[1])',
      'from api_web import routeur as R',
      'def req(**k):',
      '    return json.loads(R.traiter(json.dumps(dict(module="profil", **k))))',
      'def nu(t):',
      '    return re.sub(r"[\\s\\u200b]+", "", html.unescape(re.sub(r"<[^>]+>", "", t)))',
      'def lu(r):',
      '    barre = next((v["svg"] for v in r["vues"] if v["cle"] == "barre"), "")',
      '    return {"resultat": nu(r["resultat"]), "dessin": nu("|".join(re.findall(r"<text[^>]*>(.*?)</text>", barre, re.S))),',
      '            "vues": [v["cle"] for v in r["vues"]], "message": r.get("message") or ""}',
      // (lot C, C6) le carnet du module (la bibliothèque des PRS) voyage avec chaque requête, comme l'écran le joint
      'carnet = []',
      'r = req(action="nouveau", carnet=carnet)',
      'out = [lu(r)]',
      'for nom, rub, chemin, valeur, geste, quoi in json.loads(sys.argv[2]):',
      '    if geste == "choisir":',
      '        r = req(action="choisir", etat=r["etat"], role=chemin, nom=valeur, carnet=carnet)',
      '    else:',
      '        r = req(action="modifier", etat=r["etat"], chemin=chemin.split("/"), valeur=valeur, carnet=carnet)',
      '    assert r.get("ok"), (nom, r)',
      '    carnet = r.get("carnet", carnet)',
      '    out.append(lu(r))',
      'print(json.dumps(out))',
    ].join('\n');
    const racineB = path.join(__dirname, '..', '..');
    const ft = cpB.spawnSync(PYB, ['-c', TEMOIN, racineB, JSON.stringify(GESTES)], { encoding: 'utf8', cwd: racineB, maxBuffer: 1 << 26 });
    let temoin = null;
    try { temoin = JSON.parse(ft.stdout.trim().split('\n').pop()); } catch (e) { /* le contrôle rougit */ }
    verif(`barres : le témoin — le moteur du dépôt, hors du navigateur — rejoue la barre neuve et les ${GESTES.length} gestes`,
      !!temoin && temoin.length === GESTES.length + 1 && temoin.every((t) => t.resultat.length > 40), String(ft.stderr || '').slice(-300));
    const ftP = cpB.spawnSync(PYB, ['-c', TEMOIN, racineB, JSON.stringify(GESTES_PRS)], { encoding: 'utf8', cwd: racineB, maxBuffer: 1 << 26 });
    let temoinP = null;
    try { temoinP = JSON.parse(ftP.stdout.trim().split('\n').pop()); } catch (e) { /* le contrôle rougit */ }
    verif(`barres · PRS : le témoin rejoue une note neuve et les ${GESTES_PRS.length} gestes du PRS (la bibliothèque jointe à chaque requête)`,
      !!temoinP && temoinP.length === GESTES_PRS.length + 1 && temoinP.every((t) => t.resultat.length > 40), String(ftP.stderr || '').slice(-300));
    const VIS = { visibilityProperty: true, opacityProperty: true };
    // (lot B, B4 447b842 — brief v12 § 8.3 point 5) ce que l'âme DIT quand s_s ou c manquent : la vérification est faite
    // à la borne 0 ; si elle passe, « sans raidisseur (… : borne prudente) », sinon « décision impossible : … à saisir »,
    // le taux à la borne sur la ligne. s_s s'écrit en indice (« s<sub>s</sub> » : textContent « ss ») — la ligne « Âme »
    // aussi (un contrôle à part l'exige) ; « s[_\s]?s » garde le texte lisible dans le détail d'un rouge. UNE source pour
    // ce que la barre neuve demande (B4, tête finale : seul le critère 6.2.1(5) échoue, qui ne dépend pas de c — « s s à
    // saisir », plus « et c ») et pour la semelle chargée sans maintien (intégration du lot B, point 29 d : le fait, la
    // clause ; le remède suit quand le reste passe, « — 87 % si elle est tenue ; ajouter un maintien (À VÉRIFIER) »).
    const AME_NEUVE_MANQUE = 's[_\\s]?s à saisir';
    const AME_SANS_MAINTIEN = 'semelle haute sans maintien \\(EN 1993-1-5, 6\\.1\\(1\\)\\)';
    const AME_NEUVE = new RegExp(`décision impossible : ${AME_NEUVE_MANQUE}`);
    // ce que la page montre, comme le témoin le dit : le texte des résultats, les textes du dessin de la barre, les vues
    // (la marque « Module à vérifier », au pied des résultats, est posée par la page — js/marques.js — et non par le moteur)
    const lireB = (pg) => pg.evaluate(() => {
      const nu = (t) => String(t || '').replace(/[\s\u200b]+/g, '');
      const sansMarque = (r) => { if (!r) return ''; const c = r.cloneNode(true); c.querySelectorAll('.et-verif').forEach((x) => x.remove()); return c.textContent; };
      return { resultat: nu(sansMarque(document.querySelector('#resultat'))),
        dessin: nu([...document.querySelectorAll('#stage .view[data-vue="barre"] .draw svg text')].map((t) => t.textContent).join('|')),
        vues: [...document.querySelectorAll('#vues [data-vue]')].map((b) => b.dataset.vue) };
    });
    // (mise à jour 1, § 1.4 — le harnais suit : le bloc des grosses pastilles est retiré, le panneau commence par le nom de la
    // barre, la ligne « Profilé », puis les CARTES) ce que chaque méthode dit, lu sur SA carte : son nom long et la ligne qui
    // gouverne (« Méthode ELS (NBN B 51-001) · déversement »), le taux de cette ligne et sa couleur, le texte de la carte entière
    // (son état, ses lignes, ses messages), la ligne qui gouverne seule (``gouv``) et la fenêtre qu'elle ouvre (``calcul``)
    const NOMS_CARTES_B = { 'ELS': 'Méthode ELS (NBN B 51-001)', 'Eurocode 3': 'Eurocode 3' };
    const verdictsB = (pg) => pg.$$eval('#resultat .et-bloc[data-theme]', (bs, [VIS, NOMS]) => bs.filter((b) => b.checkVisibility(VIS)).map((b) => {
      const n = ((b.querySelector('.et-bloc-t .n') || {}).textContent || '').trim();
      if (!NOMS[n]) return null;
      const gv = b.querySelector('.el.vc.gov') || b.querySelector('.el.vc[data-calcul]');
      const c = gv && gv.querySelector('.pct'), mot = gv && gv.querySelector('.et-mot');
      const t = gv ? ((gv.querySelector('.l1 b') || {}).textContent || '').trim() : '';
      const lettres = (e) => (e ? [...e.classList].filter((k) => k.length === 1).join('') : '');
      return { methode: t ? `${NOMS[n]} · ${t[0].toLowerCase()}${t.slice(1)}` : NOMS[n], taux: c ? parseFloat(c.textContent.replace(/[^\d,]/g, '').replace(',', '.')) : null,
        // la couleur de la MÉTHODE : celle de sa carte (une méthode « à vérifier » dont la ligne qui gouverne est verte n'est pas verte)
        niveau: ({ ok: 'p', warn: 'f', nok: 'r', inc: 'c' })[[...b.classList].find((k) => k !== 'et-bloc')] || lettres(c) || lettres(mot) || '',
        calcul: gv ? gv.dataset.calcul || null : null, gouv: gv ? gv.textContent.replace(/\s+/g, ' ').trim() : '', texte: b.textContent.replace(/\s+/g, ' ').trim() };
    }).filter(Boolean), [VIS, NOMS_CARTES_B]);
    // (mise à jour 1) la ligne « Âme » sous les verdicts est partie avec eux : ce que l'âme demande se lit dans SA carte
    const ligneAmeB = (pg) => pg.evaluate((VIS) => { const x = document.querySelector('#resultat .pf-vame'); return !!x && x.checkVisibility(VIS); }, VIS);
    // le dessin de la vue ouverte, comme l'œil le voit : sa taille, sa place dans l'écran, ses textes — ceux qui sortent du
    // dessin ou n'ont pas de taille sont comptés, et ceux qui se RECOUVRENT (plus de 1 px dans les deux sens : la cote du
    // minimum de V passait sur la légende des maintiens d'une poutre continue — vu sur une capture, 14/11/2026)
    const dessinB = (pg) => pg.evaluate((VIS) => {
      const d = [...document.querySelectorAll('.view.on .draw')].find((e) => e.checkVisibility(VIS));
      const svg = d && d.querySelector(':scope > svg');
      if (!svg || !svg.checkVisibility(VIS)) return null;
      const r = svg.getBoundingClientRect();
      const textes = [...svg.querySelectorAll('text')].map((t) => ({ t: t.textContent.trim(), r: t.getBoundingClientRect() }));
      const hors = textes.filter((x) => !(x.r.width > 0 && x.r.height > 0 && x.r.left >= r.left - 1 && x.r.right <= r.right + 1 && x.r.top >= r.top - 1 && x.r.bottom <= r.bottom + 1)).map((x) => x.t.slice(0, 30));
      const hs = textes.map((x) => x.r.height).filter((h) => h > 0).sort((a, b) => a - b);
      const dessus = [];
      textes.forEach((a, i) => textes.slice(i + 1).forEach((z) => {
        if (Math.min(a.r.right, z.r.right) - Math.max(a.r.left, z.r.left) > 1 && Math.min(a.r.bottom, z.r.bottom) - Math.max(a.r.top, z.r.top) > 1) dessus.push(`${a.t.slice(0, 24)} / ${z.t.slice(0, 24)}`);
      }));
      return { l: Math.round(r.width), h: Math.round(r.height), dedans: r.left >= -0.5 && r.right <= innerWidth + 0.5 && r.top >= -0.5, textes: textes.map((x) => x.t), hors, dessus,
        texte: hs.length ? Math.round(hs[Math.floor(hs.length / 2)] * 10) / 10 : null };
    }, VIS);
    const calmeB = (pg) => pg.waitForFunction(() => !document.querySelector('.calcule.on'), null, { timeout: 60000 });
    const ouvrirRubB = async (pg, k) => {
      if (!k) return;
      if (!(await pg.$eval(`#donnees .sec[data-sec="${k}"]`, (x) => x.classList.contains('open')))) await pg.click(`#donnees .sec[data-sec="${k}"] > .sechd`);
      await pg.waitForTimeout(160);
    };
    // un geste de la colonne de gauche, comme l'ingénieur le fait : la rubrique ouverte, puis le champ (Entrée), le menu ou le bouton
    const gesteB = async (pg, [, rub, chemin, valeur, geste]) => {
      await ouvrirRubB(pg, rub);
      if (geste === 'champ') { const s = `#donnees input[data-chemin="${chemin}"]`; await pg.fill(s, String(valeur)); await pg.press(s, 'Enter'); }
      else if (geste === 'menu') await pg.selectOption(`#donnees select[data-chemin="${chemin}"]`, String(valeur));
      else if (geste === 'case') {          // (lot C, C3) une case : cochée (« true ») ou non — touchée seulement si elle doit changer
        const s = `#donnees input[data-chemin="${chemin}"]`;
        if ((await pg.isChecked(s)) !== (valeur === 'true')) await pg.click(`#donnees label.case:has(> input[data-chemin="${chemin}"])`);
      } else await pg.click(`#donnees [data-chemin="${chemin}"][data-valeur="${valeur}"]`);
      await pg.waitForTimeout(120);
      await calmeB(pg);
    };
    const toastB = (pg) => pg.evaluate(() => { const t = document.getElementById('toast'); return { vu: !!t && !t.hidden && t.checkVisibility(), texte: t ? t.textContent : '', erreur: !!t && t.classList.contains('erreur') }; });
    {
      const c = await b.newContext({ viewport: { width: 1440, height: 900 } });
      const g = await c.newPage();
      g.erreurs = [];
      g.on('pageerror', (e) => g.erreurs.push(e.message));
      g.on('console', (m) => { if (m.type() === 'error') g.erreurs.push(m.text().slice(0, 300)); });
      // la page montre ce que le témoin dit (on attend jusqu'à 20 s que le résultat y soit ; puis on LIT, et on compare)
      const parite = async (i, tem = temoin) => {
        const att = tem && tem[i];
        if (!att) return { ok: false, detail: 'pas de témoin' };
        await g.waitForFunction((res) => { const r = document.querySelector('#resultat'); if (!r) return false; const c = r.cloneNode(true); c.querySelectorAll('.et-verif').forEach((x) => x.remove());
          return String(c.textContent || '').replace(/[\s\u200b]+/g, '') === res; }, att.resultat, { timeout: 20000 }).catch(() => {});
        const lu = await lireB(g);
        const ecarts = ['resultat', 'dessin'].filter((k) => lu[k] !== att[k]).concat(JSON.stringify(lu.vues) === JSON.stringify(att.vues) ? [] : ['vues']);
        const premier = (a, z) => { let k = 0; while (k < a.length && a[k] === z[k]) k += 1; return `à ${k} : page « ${a.slice(Math.max(0, k - 30), k + 50)} » · témoin « ${z.slice(Math.max(0, k - 30), k + 50)} »`; };
        return { ok: !ecarts.length, detail: ecarts.map((k) => (k === 'vues' ? `vues ${lu.vues} / ${att.vues}` : `${k} ${premier(lu[k], att[k])}`)).join(' ; ').slice(0, 500) };
      };
      try {
        await pretEcran(g, { apres: await ouvrir(g, `${BASE}/${PAGE_B}?${new URLSearchParams({ nom: 'Barres en acier', chantier: 'Essai barres' })}`) });
        await calmeB(g);
        // ---- la barre neuve
        const p0 = await parite(0);
        const v0 = await verdictsB(g);
        // (lot B, B1 c30627d · 622972c : la méthode ELS vérifie le déversement des classeurs par défaut — 74 % en flexion → 88 %)
        verif('barres : la barre neuve (IPE 300, 6 m, tenue à mi-portée) — une carte par méthode (plus de bloc des grosses pastilles), la méthode ELS (NBN B 51-001) à 88 % (déversement), l\'Eurocode 3 à 58 % (déversement), verts ; la page dit ce que dit le témoin',
          p0.ok && v0.length === 2 && !(await g.$('#resultat .pf-verdicts')) && /^Méthode ELS \(NBN B 51-001\) · déversement/.test(v0[0].methode) && v0[0].taux === 88 && /^Eurocode 3 · déversement/.test(v0[1].methode) && v0[1].taux === 58
          && v0.every((v) => v.niveau === 'p'), p0.detail || JSON.stringify(v0));
        const d0 = await dessinB(g);
        verif('barres : la barre est DESSINÉE — visible, à sa taille (400 × 300 au moins), dans l\'écran, chacun de ses textes dans le dessin et aucun sur un autre : les deux charges, la portée, les extrema de M et de V',
          !!d0 && d0.l >= 400 && d0.h >= 300 && d0.dedans && !d0.hors.length && !d0.dessus.length && d0.textes.filter((t) => t === '5 kN/m').length === 2
          && ['L = 6,00 m', '66,7', '44,5', '−44,5', 'A', 'B', 'M (ELU)', 'V (ELU)'].every((t) => d0.textes.includes(t)), JSON.stringify(d0).slice(0, 500));
        await g.screenshot({ path: path.join(OUT, 'site_barres_neuve_pc.png') });
        // la ligne qui gouverne chaque carte ouvre SA fenêtre de calcul : les nombres de la ligne s'y retrouvent
        const fenetres = [];
        for (let i = 0; i < v0.length; i++) {
          await g.click(`#resultat .et-bloc .el.vc[data-calcul="${v0[i].calcul}"]`);
          await g.waitForSelector('.flyout.on.calcul', { timeout: 10000 }).catch(() => {});
          await g.waitForTimeout(200);
          const f = await g.evaluate((VIS) => { const x = document.querySelector('.flyout.on.calcul'); if (!x || !x.checkVisibility(VIS)) return null; const r = x.getBoundingClientRect();
            return { texte: x.textContent.replace(/[\s]+/g, ' '), dedans: r.left >= -0.5 && r.right <= innerWidth + 0.5 && r.top >= -0.5 && r.bottom <= innerHeight + 0.5, egal: (x.textContent.match(/=/g) || []).length }; }, VIS);
          const nombres = (v0[i].gouv.match(/\d+,\d+/g) || []).slice(0, 2);
          fenetres.push({ methode: v0[i].methode, vue: !!f, dedans: !!f && f.dedans, nombres, absents: f ? nombres.filter((n) => !f.texte.includes(n)) : nombres, egal: f ? f.egal : 0 });
          if (i === 0) await g.screenshot({ path: path.join(OUT, 'site_barres_calcul_pc.png') });
          await g.keyboard.press('Escape');
          await g.waitForTimeout(150);
        }
        verif('barres : la ligne qui gouverne chaque carte ouvre SA fenêtre de calcul, dans l\'écran — des formules (« = »), et les deux nombres que la ligne compare',
          fenetres.length === 2 && fenetres.every((f) => f.vue && f.dedans && f.nombres.length === 2 && !f.absents.length && f.egal >= 3), JSON.stringify(fenetres));
        await g.click('#resultat .et-tout[data-calcul]');
        await g.waitForSelector('.flyout.on.calcul', { timeout: 10000 }).catch(() => {});
        await g.waitForTimeout(200);
        const tout = await g.evaluate(() => { const x = document.querySelector('.flyout.on.calcul'); return x ? x.textContent.replace(/[\s]+/g, ' ') : ''; });
        // (lot B, B1 : la méthode ELS n'a plus de ligne « Flexion » — le déversement des classeurs la couvre, σ_adm,d ≤ σ_adm)
        // (lot C, C2 — le harnais suit : les cas permanents au même γ s'écrivent « G », la combinaison de service « G + Q » ;
        // intégration de la vague 1 : le texte de la fenêtre colle ses cellules — « DéversementG + Q · x », « G + Qdéversement » —,
        // une borne de mot \b n'y tient jamais : « G + Q » cherché tel quel, l'ancien nom « Poids propre + G + Q » refusé)
        verif('barres : « Tout le calcul » d\'une méthode ouvre ses combinaisons et toutes ses vérifications (« G + Q », déversement, contrainte équivalente)',
          /G \+ Q/.test(tout) && !/Poids propre \+ G/.test(tout) && /[Dd]éversement/.test(tout) && /[Cc]ontrainte équivalente/.test(tout), tout.slice(0, 200));
        await g.keyboard.press('Escape');
        await g.waitForTimeout(150);
        // (lot B, B1 c30627d · 622972c · 3c0936d) le bloc ELS : la ligne « Déversement » (H-DEV) gouverne, puis la contrainte
        // équivalente ; la ligne ouvre SON calcul — les élancements du classeur (λ_e,d, φ_d), σ_adm,d, η, et la correction du
        // classeur, dite (brief v12 § 6.7 : « signale chacune dans la note »)
        const els0 = await g.evaluate((VIS) => { const bl = [...document.querySelectorAll('#resultat .et-bloc[data-theme]')].find((x) => ((x.querySelector('.et-bloc-t .n') || {}).textContent || '').trim() === 'ELS');
          if (!bl || !bl.checkVisibility(VIS)) return null;
          return { etat: bl.querySelector('.et-bloc-t .e').textContent.replace(/\s+/g, ' ').trim(),
            lignes: [...bl.querySelectorAll('.el.vc')].filter((x) => x.checkVisibility(VIS)).map((x) => ({ id: x.dataset.calcul, gov: x.classList.contains('gov'), t: x.textContent.replace(/\s+/g, ' ').trim() })) }; }, VIS);
        await g.click('#resultat .et-bloc .el.vc[data-calcul="h-H-DEV"]');
        await g.waitForSelector('.flyout.on.calcul', { timeout: 10000 }).catch(() => {});
        await g.waitForTimeout(200);
        const dev0 = await g.evaluate((VIS) => { const x = document.querySelector('.flyout.on.calcul'); if (!x || !x.checkVisibility(VIS)) return null; const r = x.getBoundingClientRect();
          return { texte: x.textContent.replace(/[\s]+/g, ' '), dedans: r.left >= -0.5 && r.right <= innerWidth + 0.5 && r.top >= -0.5 && r.bottom <= innerHeight + 0.5, egal: (x.textContent.match(/=/g) || []).length }; }, VIS);
        // (lot C, C4 — le harnais suit : l'en-tête du bloc ne redit plus le taux — le verdict le dit, une fois ; une 3e ligne,
        // « 1 correction des classeurs », ouvre les écarts avec les classeurs du bureau, brief § 6.7)
        verif('barres : le bloc ELS de la barre neuve — « Conforme » (le taux au seul verdict), la ligne « Déversement » (88 %, celle qui gouverne : σ M 84,2 ≤ σ adm,d 95,3 N/mm²), puis « Contrainte équivalente », puis « 1 correction des classeurs » ; la ligne ouvre SON calcul, dans l\'écran — λ e,d, φ d, σ adm,d = 95,26 N/mm², η = 88,4 %, et la correction du classeur, dite',
          !!els0 && els0.etat === 'Conforme' && els0.lignes.length === 3 && els0.lignes[0].id === 'h-H-DEV' && els0.lignes[0].gov && /^Déversement\s?88\s?%/.test(els0.lignes[0].t)
          && /84,2 ≤ σ\s?adm,d 95,3 N\/mm²/.test(els0.lignes[0].t) && /^Contrainte équivalente/.test(els0.lignes[1].t)
          && els0.lignes[2].id === 'ecarts' && els0.lignes[2].t === '1 correction des classeurs'
          && !!dev0 && dev0.dedans && /λ\s?e,d/.test(dev0.texte) && /φ\s?d/.test(dev0.texte) && /95,26 N\/mm²/.test(dev0.texte) && /88,4 %/.test(dev0.texte)
          && /Correction du classeur : /.test(dev0.texte) && dev0.egal >= 12, JSON.stringify({ els0, dev0: dev0 && { ...dev0, texte: dev0.texte.slice(0, 300) } }).slice(0, 700));
        await g.screenshot({ path: path.join(OUT, 'site_barres_els_deversement_pc.png') });
        await g.keyboard.press('Escape');
        await g.waitForTimeout(150);
        // (lot C, C4 — brief § 6.7) la ligne « 1 correction des classeurs » ouvre les ÉCARTS AVEC LES CLASSEURS DU BUREAU : une ligne
        // par correction que le moteur rend (la barre neuve : la ligne « axe faible » du déversement), où elle joue ; jamais un choix du
        // bureau (f_y nominale, s, C, C_d) ; lue comme l'œil la voit : dans l'écran
        await g.click('#resultat .el.vc[data-calcul="ecarts"]');
        await g.waitForSelector('.flyout.on.calcul', { timeout: 10000 }).catch(() => {});
        await g.waitForTimeout(200);
        const ec0 = await g.evaluate((VIS) => { const x = document.querySelector('.flyout.on.calcul'); if (!x || !x.checkVisibility(VIS)) return null; const r = x.getBoundingClientRect();
          return { titre: (x.querySelector('.fl-h b') || {}).textContent || '', lignes: [...x.querySelectorAll('.vtab tbody td.nm')].filter((t) => t.checkVisibility(VIS)).map((t) => t.textContent.replace(/\s+/g, ' ').trim()),
            dedans: r.left >= -0.5 && r.right <= innerWidth + 0.5 && r.top >= -0.5 && r.bottom <= innerHeight + 0.5 }; }, VIS);
        // (lot C, C4 — reprise, le harnais suit : « où » est dit sous la correction, « Joue sur : déversement », plus dans la pastille)
        verif('barres : « 1 correction des classeurs » ouvre les écarts avec les classeurs du bureau, dans l\'écran — une ligne, la correction « axe faible », « Joue sur : déversement » dessous, aucun choix du bureau',
          !!ec0 && ec0.dedans && /écarts avec les classeurs du bureau/.test(ec0.titre) && ec0.lignes.length === 1 && /axe faible/.test(ec0.lignes[0]) && /Joue sur : déversement$/.test(ec0.lignes[0])
          && !ec0.lignes.some((t) => /nominale|s = 1,5|C = 1/.test(t)), JSON.stringify(ec0));
        await g.keyboard.press('Escape');
        await g.waitForTimeout(150);
        // le bloc de l'âme : une ligne par appui ; chacune ouvre la fenêtre de SON lieu. (lot B, B4 : s_s et c ne sont plus
        // supposés — non saisis, ils sont pris à leur borne 0 ; aux appuis de la barre neuve, le critère 6.2.1(5) y vaut 157 % :
        // la décision est IMPOSSIBLE, le bloc dit « Bloqué » (lot C, C0c — le harnais suit : « À vérifier » avant), la ligne « Âme »
        // sous les verdicts dit ce qu'il faut saisir —
        // lue comme l'œil la voit : entière, dans l'écran)
        const ame0 = await g.evaluate((VIS) => { const bl = [...document.querySelectorAll('#resultat .et-bloc[data-theme]')].find((x) => /Âme et raidisseurs/.test((x.querySelector('.et-bloc-t .n') || {}).textContent || ''));
          if (!bl || !bl.checkVisibility(VIS)) return null;
          const r = bl.getBoundingClientRect();
          return { etat: bl.querySelector('.et-bloc-t .e').textContent.replace(/\s+/g, ' ').trim(), lignes: [...bl.querySelectorAll('.el.vc')].filter((x) => x.checkVisibility(VIS)).map((x) => x.textContent.replace(/\s+/g, ' ').trim()),
            dedans: r.left >= -0.5 && r.right <= innerWidth + 0.5 }; }, VIS);
        // (mise à jour 1, § 1.4 — le harnais suit : la ligne « Âme » sous les verdicts est partie avec eux ; la carte de l'âme dit
        // chaque appui et ce qu'il demande)
        verif('barres : la carte « Âme et raidisseurs » de la barre neuve — « Bloqué », une ligne par appui (« décision impossible : s s à saisir », 157 % à la borne s s = 0, c = 0), dans l\'écran ; plus de ligne « Âme » au-dessus des cartes',
          !!ame0 && /^Bloqué$/.test(ame0.etat) && ame0.lignes.length === 2 && /^Appui A/.test(ame0.lignes[0]) && /^Appui B/.test(ame0.lignes[1])
          && ame0.lignes.every((t) => AME_NEUVE.test(t) && /157\s?%/.test(t)) && ame0.dedans && !(await ligneAmeB(g)), JSON.stringify(ame0));
        // (lot B) ce que l'œil LIT de la carte de l'âme : s_s en indice, comme le message (« s s »)
        verif('barres : la carte de l\'âme écrit s s en indice — aucun « s_s » à l\'écran',
          !!ame0 && !ame0.lignes.some((t) => /s_s/.test(t)), JSON.stringify(ame0 && ame0.lignes));
        await g.click('#resultat .et-bloc .el.vc[data-calcul^="a-A-L00"]');
        await g.waitForSelector('.flyout.on.calcul', { timeout: 10000 }).catch(() => {});
        await g.waitForTimeout(200);
        const lieu0 = await g.evaluate((VIS) => { const x = document.querySelector('.flyout.on.calcul'); if (!x || !x.checkVisibility(VIS)) return null; const r = x.getBoundingClientRect();
          return { texte: x.textContent.replace(/[\s]+/g, ' '), dedans: r.left >= -0.5 && r.right <= innerWidth + 0.5 && r.top >= -0.5 && r.bottom <= innerHeight + 0.5, egal: (x.textContent.match(/=/g) || []).length }; }, VIS);
        verif('barres : la ligne d\'un appui ouvre la fenêtre de SON lieu, dans l\'écran — « appui A », la décision impossible (« s s à saisir »), la vérification faite à la borne (« s s = 0, c = 0 (borne prudente) ») : le critère 6.2.1(5) à 157 %, la résistance de l\'âme (F_cr = 485,6 kN, l_y, F_Rd = 58 kN)',
          !!lieu0 && lieu0.dedans && /appui A/.test(lieu0.texte) && new RegExp(`[Dd]écision impossible : ${AME_NEUVE_MANQUE}`).test(lieu0.texte) && /borne prudente/.test(lieu0.texte) && /157\s?%/.test(lieu0.texte)
          && /485,6 kN/.test(lieu0.texte) && /58 kN/.test(lieu0.texte) && lieu0.egal >= 12,       // (lot C, C4 — le harnais suit : « non saisie », une hypothèse du bloc, est dans « Tout le calcul »)
          JSON.stringify(lieu0).slice(0, 400));
        await g.screenshot({ path: path.join(OUT, 'site_barres_ame_lieu_pc.png') });
        await g.keyboard.press('Escape');
        await g.waitForTimeout(150);
        // les quatre vues, chacune un dessin visible à sa taille (mise à jour 1, étape 2 : « Contraintes », après « Section »)
        for (const k of ['section', 'contraintes', 'taux', 'barre']) {
          await g.click(`#vues [data-vue="${k}"]`);
          await g.waitForTimeout(250);
          const dv = await dessinB(g);
          verif(`barres : la vue « ${k} » est un dessin visible à sa taille, chacun de ses textes dans le dessin et aucun sur un autre`, !!dv && dv.l >= 300 && dv.h >= 200 && dv.textes.length >= 4 && !dv.hors.length && !dv.dessus.length,
            JSON.stringify({ ...dv, textes: dv ? dv.textes.length : 0 }).slice(0, 400));
          if (k !== 'barre') await g.screenshot({ path: path.join(OUT, `site_barres_vue_${k}_pc.png`) });
        }
        // ---- les gestes, l'un après l'autre ; après chacun, la page dit ce que dit le témoin
        let avant = v0;
        for (let i = 0; i < GESTES.length; i++) {
          const G = GESTES[i], [nom, , chemin, valeur, geste, quoi] = G;
          let plus = true, detail = '';
          try {
            if (geste === 'choisir') {
              // le sélecteur : ouvert depuis la ligne « Profilé » des résultats
              const t0 = Date.now();
              await g.click('#resultat .prof[data-pk="profil"]');
              await g.waitForSelector('.flyout.on.picker .pk-row', { timeout: 60000 });
              const dt = Date.now() - t0;
              const sel = await g.evaluate(() => { const rows = [...document.querySelectorAll('.flyout.on.picker .pk-row')];
                return { n: rows.length, cur: rows.filter((r) => r.classList.contains('cur')).map((r) => r.dataset.choix), opt: rows.filter((r) => r.classList.contains('opt')).map((r) => r.dataset.choix),
                  pastilles: rows.filter((r) => r.querySelector('.chip')).length, masses: rows.map((r) => parseFloat(r.querySelector('.kg').textContent.replace(/\s/g, '').replace(',', '.'))) }; });
              const triees = sel.masses.every((m, k) => !k || m >= sel.masses[k - 1]);
              plus = sel.n >= 15 && sel.cur.join() === 'IPE 300' && sel.opt.length === 1 && sel.pastilles === sel.n && triees;
              detail = `${JSON.stringify({ ...sel, masses: `${sel.masses.length} masses, ${triees ? 'croissantes' : `dans le désordre : ${sel.masses.join(' ')}`}` })} · ouvert en ${dt} ms`;
              await g.screenshot({ path: path.join(OUT, 'site_barres_selecteur_pc.png') });
              await g.click(`.flyout.on.picker .pk-row[data-choix="${valeur}"]`);
              await g.waitForTimeout(150);
              await calmeB(g);
            } else {
              await gesteB(g, G);
            }
          } catch (e) { plus = false; detail = String(e.message).split('\n')[0]; }
          const dit = await toastB(g);           // (lu tout de suite : un message ne reste que quelques secondes)
          const par = await parite(i + 1);
          const v = await verdictsB(g);
          const d = (await lireB(g)).dessin;
          if (quoi === 'charge') plus = v.length === 2 && v[0].taux > avant[0].taux && v[1].taux > avant[1].taux && d.includes('12kN/m');
          else if (quoi === 'ponctuelle') plus = d.includes('|10kN|') && await g.isVisible('#donnees input[data-chemin="cas/1/charges/1/v"]');
          else if (quoi === 'sans_ponctuelle') plus = !d.includes('|10kN|') && !(await g.$('#donnees input[data-chemin="cas/1/charges/1/v"]'));
          else if (quoi === 'neuve') plus = v.length === 2 && v[0].taux === 88 && v[1].taux === 58;
          else if (quoi === 'sans_maintien') plus = v.length === 2 && v[0].niveau === 'r' && v[0].taux > 100 && v[1].niveau === 'r' && v[1].taux > 100;
          else if (quoi === 'continue') plus = ['|A|', '|B|', '|C|', '|D|'].every((t) => d.includes(t)) && (await g.$$eval('#donnees input[data-chemin^="travees/"]', (e) => e.length)) === 3;
          else if (['borne', 'appui_100', 'raidisseur', 'sans_raidisseur', 'par_ame'].includes(quoi)) {
            // l'âme : l'état de son bloc, ses lignes, les plats dessinés sur la barre (mise à jour 1 : la ligne « Âme » sous les
            // verdicts est partie avec eux — ``bande`` doit rester absente)
            const a = await g.evaluate((VIS) => { const bl = [...document.querySelectorAll('#resultat .et-bloc[data-theme]')].find((x) => /Âme et raidisseurs/.test((x.querySelector('.et-bloc-t .n') || {}).textContent || ''));
              const bande = document.querySelector('#resultat .pf-vame');
              return { etat: bl ? bl.querySelector('.et-bloc-t .e').textContent.replace(/\s+/g, ' ').trim() : null,
                lignes: bl ? [...bl.querySelectorAll('.el.vc')].filter((x) => x.checkVisibility(VIS)).map((x) => x.textContent.replace(/\s+/g, ' ').trim()) : [],
                bande: bande && bande.checkVisibility(VIS) ? { texte: bande.textContent.replace(/\s+/g, ' ').trim(), or: bande.classList.contains('warn'), inc: bande.classList.contains('inc') } : null,
                plats: [...document.querySelectorAll('#stage .view[data-vue="barre"] .draw svg rect[fill="#B45309"]')].filter((x) => x.checkVisibility(VIS)).map((x) => { const r = x.getBoundingClientRect(); return Math.round(r.width) + '×' + Math.round(r.height); }) }; }, VIS);
            // (lot B, B4) s_s et c non saisis, la charge plus faible : la vérification à la borne 0 PASSE — l'âme le dit
            if (quoi === 'borne') plus = /^Sans raidisseur · 83\s?%$/.test(a.etat || '') && a.lignes.length === 2 && /^Appui A/.test(a.lignes[0]) && /^Appui B/.test(a.lignes[1])
              && a.lignes.every((t) => /83\s?%/.test(t) && /· s[_\s]?s = 0, c = 0 : borne prudente$/.test(t) && !/sans raidisseur/.test(t)) && !a.bande && !a.plats.length;   // (lot C, C4 — le harnais suit : « sans raidisseur » une fois, dans l'en-tête)
            else if (quoi === 'appui_100') plus = /^Sans raidisseur · 22\s?%$/.test(a.etat || '') && a.lignes.length === 2 && a.lignes.every((t) => /199,8/.test(t) && /· c = 0 : borne prudente$/.test(t) && !/sans raidisseur/.test(t))
              && !a.bande && !a.plats.length && (await g.inputValue('#donnees input[data-chemin="appuis/ss"]')) === '100';
            else if (quoi === 'raidisseur') {
              // (lot B, B4) la charge à 0,50 m n'a ni s_s saisie, ni maintien de la semelle haute à son droit : sa décision est
              // IMPOSSIBLE ; l'appui A, lui, demande ses plats — la ligne « Âme » dit les deux, en gris (inc), plus en or ; le
              // lieu en tête, sans « décision impossible : » derrière lui (intégration, point 29 c)
              plus = /^Bloqué · 89\s?%$/.test(a.etat || '') && !a.bande
                && a.lignes.length === 3 && /^Appui A\s?89\s?%\s?2 plats 70 × 10 mm/.test(a.lignes[0])
                && new RegExp(`^Charge à 0,50 m\\s?122\\s?%\\s?décision impossible : ${AME_NEUVE_MANQUE} ; ${AME_SANS_MAINTIEN}$`).test(a.lignes[1])
                && /^Appui B.*sans raidisseur \(c = 0 : borne prudente\)$/.test(a.lignes[2])
                && a.plats.length === 2 && a.plats.every((t) => parseInt(t.split('×')[1], 10) >= 8)
                && d.includes('raidisseurtransversal') && await g.isVisible('#donnees input[data-chemin="cas/0/charges/1/ss"]');
              await g.screenshot({ path: path.join(OUT, 'site_barres_raidisseur_pc.png') });
            } else if (quoi === 'sans_raidisseur') plus = /^À vérifier · 89\s?%$/.test(a.etat || '') && !a.bande
              && a.plats.length === 2 && a.lignes.length === 3 && /^Appui A.*2 plats 70 × 10 mm/.test(a.lignes[0])
              && new RegExp(`^Charge à 0,50 m\\s?87\\s?%\\s?${AME_SANS_MAINTIEN} ; ajouter un maintien \\(À VÉRIFIER\\)$`).test(a.lignes[1]) && d.includes('raidisseurtransversal');
            else plus = a.lignes.length === 1 && /^Charge à 0,50 m/.test(a.lignes[0]) && !(await g.$('#donnees input[data-chemin="appuis/ss"]'));
            detail = JSON.stringify(a).slice(0, 400);
          } else if (quoi === 'historique' || quoi === 'ec3') {
            // (mise à jour 1, § 1.3–1.4 — le harnais suit : le segment est la « Méthode affichée », pour l'écran ET la note ; l'écran
            // ne montre que la carte de la méthode affichée, l'âme, et plus de comparaison)
            const blocsM = await g.$$eval('#resultat .et-bloc .et-bloc-t .n', (e, VIS) => e.filter((x) => x.checkVisibility(VIS)).map((x) => x.textContent.trim()), VIS);
            const seg = await g.$eval('#donnees [data-chemin="impression"].on, #donnees [data-chemin="impression"][aria-pressed="true"]', (x) => x.dataset.valeur).catch(() => null);
            plus = v.length === 1 && (quoi === 'historique' ? /^Méthode ELS \(NBN B 51-001\)/ : /^Eurocode 3/).test(v[0].methode)
              && blocsM.join() === `${quoi === 'historique' ? 'ELS' : 'Eurocode 3'},Âme et raidisseurs` && seg === quoi;
            detail = JSON.stringify({ v: v.map((x) => x.methode), blocsM, seg });
          } else if (quoi === 'console') {
            // (lot C, C0b) la console de 3 m : sa longueur de flambement automatique (2,1·L = 6,3 m) ; l'Eurocode 3 non couvert —
            // sa puce n'est ni verte ni orange, et la raison se lit sous le verdict, en une ligne. (Reprise de C0 — le harnais a
            // trouvé : ces gestes viennent APRÈS « les efforts imposés » et « retour à la barre chargée », qui copiaient L_y = 6 et
            // L_z = 3 en données : la console gardait L_z = 3 m saisi, « auto · 3 ». Corrigé dans api_web/profil.py (COPIEES) ; le
            // contrôle lit maintenant ce que l'œil voit du champ — VIDE, et « auto · 6,3 » — pas seulement son texte d'attente.)
            await ouvrirRubB(g, 'mt');
            const lz = await g.$eval('#donnees input[data-chemin="flambement/z/L"]', (e) => ({ v: e.value, ph: e.placeholder })).catch(() => null);
            const ec3 = v.find((x) => /^Eurocode 3/.test(x.methode));
            // (mise à jour 1 — le harnais suit : « + 1 non couvert : flexion composée » était sous le verdict ; la carte de
            // l'Eurocode 3 dit son état, et la ligne de la flexion composée « non couvert »)
            plus = !!lz && lz.v === '' && lz.ph === 'auto · 6,3' && !!ec3 && !['p', 'f'].includes(ec3.niveau) && /Flexion composée et flambement \(6\.61\), \(6\.62\)\s?non couvert/.test(ec3.texte);
            detail = JSON.stringify({ lz, ec3 });
          } else if (quoi === 'selecteur') {
            // (le témoin, lui, n'a PAS ouvert le sélecteur avant de choisir : la page, qui l'a ouvert — toute la famille vérifiée
            //  —, rend quand même ce qu'il rend. Le résultat d'une note ne dépend pas de ce qui a été ouvert avant.)
            const retenu = await g.$eval('#resultat .prof[data-pk="profil"] > span:not(.leger)', (x) => x.textContent.trim());
            const ligne = await g.$eval('#resultat .pf-profil', (x) => x.textContent.replace(/\s+/g, ' ').trim());
            plus = plus && retenu === 'IPE 330' && !/plus léger/.test(ligne) && v.length === 2 && v[0].taux < avant[0].taux;
            detail += ` · retenu ${retenu}, ligne « ${ligne} », taux ${avant.map((x) => x.taux)} → ${v.map((x) => x.taux)}`;
          } else if (quoi === 'refus') {
            // la page refuse elle-même une valeur hors des bornes du champ : elle dit la borne, le champ rougit et garde
            // ce qui a été tapé (à corriger), rien n'est envoyé au moteur
            const rouge = await g.$eval('#donnees input[data-chemin="travees/0"]', (e) => e.closest('.field').classList.contains('erreur') && e.value === '80');
            plus = dit.vu && dit.erreur && /Valeur refusée : « 80 » — entre 0,05 et 60/.test(dit.texte) && rouge;
            detail = JSON.stringify({ dit, rouge });
          } else if (quoi === 'refus_moteur') {
            await ouvrirRubB(g, 'ch');
            const rendu = await g.inputValue('#donnees input[data-chemin="cas/0/charges/0/b"]');
            await ouvrirRubB(g, 'ba');
            const portee = await g.$eval('#donnees input[data-chemin="travees/0"]', (e) => ({ v: e.value, rouge: e.closest('.field').classList.contains('erreur') }));
            plus = dit.vu && dit.erreur && /Saisie refusée/.test(dit.texte) && /cas « G »/.test(dit.texte) && rendu === '6' && portee.v === '6' && !portee.rouge;
            detail = JSON.stringify({ dit, rendu, portee });
          } else if (quoi === 'efforts') {
            const rubs = await g.$$eval('#donnees .sec[data-sec]', (e) => e.map((x) => x.dataset.sec));
            plus = rubs.join() === 'ba,ef,mt,me' && !(await g.$('#vues [data-vue="barre"]')) && v.every((x) => x.taux === null);
            detail = JSON.stringify({ rubs, v: v.map((x) => x.texte) });
          } else if (quoi === 'efforts_calcules') {
            plus = v.length === 2 && v.every((x) => x.taux > 0);
            await g.screenshot({ path: path.join(OUT, 'site_barres_efforts_pc.png') });
          } else if (quoi === 'retour') {
            const rubs = await g.$$eval('#donnees .sec[data-sec]', (e) => e.map((x) => x.dataset.sec));
            await ouvrirRubB(g, 'ch');
            plus = rubs.join() === 'ba,ch,mt,ap,me' && !!(await g.$('#vues [data-vue="barre"]')) && (await g.inputValue('#donnees input[data-chemin="cas/0/charges/0/v"]')) === '5';
          }
          verif(`barres : ${nom} — la page dit ce que dit le témoin (résultats, dessin de la barre, vues)${quoi ? `, et ${({ charge: 'les deux taux montent, le dessin écrit « 12 kN/m »',
            ponctuelle: 'la ponctuelle a sa ligne à gauche et sa flèche « 10 kN » au dessin', sans_ponctuelle: 'sa ligne et sa flèche ont disparu', neuve: 'les taux de la barre neuve reviennent (88 % et 58 %)',
            borne: 'aux appuis, l\'âme tient À LA BORNE — « Sans raidisseur · 83 % » (dit une fois, dans l\'en-tête), chaque appui « s s = 0, c = 0 : borne prudente »',
            sans_maintien: 'la méthode ELS REFUSE la barre (rouge, plus de 100 %), l\'Eurocode 3 aussi (rouge, 113 %)', continue: 'trois portées à gauche, quatre appuis au dessin (A à D)',
            appui_100: 'les appuis passent à « Sans raidisseur · 22 % » (F_Rd = 199,8 kN ; c non saisi, pris à 0 : « c = 0 : borne prudente » sur chaque ligne), plus de ligne « Âme »',
            raidisseur: 'l\'appui A demande 2 plats 70 × 10 mm (sa ligne les nomme, ils sont DESSINÉS sur la barre avec leur légende) ; à la charge (0,50 m : ni s s saisie, ni maintien de la semelle haute à son droit) la décision est IMPOSSIBLE (122 % à la borne), sa ligne le dit ; « Bloqué · 89 % » au bloc ; le champ de la longueur d\'appui de la charge',
            console: 'L z vide, « auto · 6,3 » (la console : 2,1·L — même après les efforts imposés et le retour) ; la carte de l\'Eurocode 3 n\'est PAS verte (N + M en console : non couvert), sa ligne de la flexion composée le dit',
            sans_raidisseur: 's s de la charge saisie : il ne manque plus que le maintien de la semelle haute (« semelle haute sans maintien (EN 1993-1-5, 6.1(1)) ; ajouter un maintien (À VÉRIFIER) », 87 % si elle est tenue) ; l\'appui A garde ses plats, dessinés ; « À vérifier · 89 % » au bloc', par_ame: 'les lignes des appuis disparaissent du bloc (il reste la charge), la rubrique n\'offre plus la longueur d\'appui',
            historique: 'la méthode affichée est l\'ELS (le segment le dit) : l\'écran ne montre que la carte ELS et celle de l\'âme',
            ec3: 'la méthode affichée est l\'Eurocode 3 (le segment le dit) : l\'écran ne montre que la carte de l\'Eurocode 3 et celle de l\'âme',
            selecteur: 'le sélecteur montre la famille triée par masse, ✓ sur l\'IPE 300, une seule ★, une pastille par ligne ; l\'IPE 330 retenu, le taux baisse — et la page, sélecteur ouvert, rend ce que rend le témoin, qui ne l\'a pas ouvert',
            refus: 'le refus dit la borne (« Valeur refusée : « 80 » — entre 0,05 et 60 »), le champ rougit et garde la saisie à corriger',
            refus_moteur: 'le mot du moteur se lit (« Saisie refusée : … cas « G » … »), la charge est rendue à 6 m — et la portée refusée juste avant aussi', efforts: 'la rubrique Efforts remplace Charges, la vue de la barre s\'efface, aucun taux sans effort',
            efforts_calcules: 'chaque méthode rend un taux', retour: 'la rubrique Charges revient avec ses 5 kN/m, la vue de la barre aussi' })[quoi]}` : ''}`,
            par.ok && plus, [par.detail, detail].filter(Boolean).join(' · ').slice(0, 600));
          if (v.length === 2 && v.every((x) => x.taux !== null)) avant = v;
        }
        // ---- (lot C, C6) le PRS, dans une note neuve : chaque pas, la page dit ce que dit le témoin (qui joint la bibliothèque)
        await pretEcran(g, { apres: await ouvrir(g, `${BASE}/${PAGE_B}?${new URLSearchParams({ nom: 'Barre PRS', chantier: 'Essai barres' })}`) });
        await calmeB(g);
        const p0P = await parite(0, temoinP);
        verif('barres · PRS : une note neuve — la page dit ce que dit le témoin', p0P.ok, p0P.detail);
        for (let i = 0; i < GESTES_PRS.length; i++) {
          const G = GESTES_PRS[i], [nom, , , , , quoi] = G;
          let plus = true, detail = '';
          try { await gesteB(g, G); } catch (e) { plus = false; detail = String(e.message).split('\n')[0]; }
          const dit = await toastB(g);
          const par = await parite(i + 1, temoinP);
          const v = await verdictsB(g);
          if (quoi === 'prs') {
            // la rubrique « Barre » : « PRS » choisi, sept champs en trois lignes « b × t » (la gorge sur la ligne de l'âme)
            await ouvrirRubB(g, 'ba');
            const r = await g.evaluate((VIS) => ({ seg: (document.querySelector('#donnees [data-chemin="prs"].on') || {}).dataset?.valeur || null,
              lignes: [...document.querySelectorAll('#donnees .pf-plat')].filter((x) => x.checkVisibility(VIS)).map((x) => [...x.querySelectorAll('input')].map((e) => e.dataset.chemin).join(' ')) }), VIS);
            plus = r.seg === 'prs' && r.lignes.join(' | ') === 'prs/b1 prs/t1 | prs/hw prs/tw prs/a | prs/b2 prs/t2';
            detail = JSON.stringify(r);
          } else if (quoi === 'prs_bloque') {
            // bords non saisis : la méthode ELS « Bloqué » (sa puce jamais verte, la raison en une ligne) ; l'Eurocode 3 a son taux ;
            // la rubrique relit chaque valeur tapée, dit h et la norme produit, et n'offre pas la case « soudée équivalente »
            // (PRS monosymétrique) ; le bouton du profilé : son nom et sa masse ρ·A
            await ouvrirRubB(g, 'ba');
            const r = await g.evaluate(() => ({ vals: ['b1', 't1', 'hw', 'tw', 'b2', 't2', 'a'].map((k) => (document.querySelector(`#donnees input[data-chemin="prs/${k}"]`) || {}).value),
              aide: [...document.querySelectorAll('#donnees .sec[data-sec="ba"] .hint')].map((x) => x.textContent.replace(/\s+/g, ' ')).join(' '),
              case_: !!document.querySelector('#donnees [data-chemin="prs/soudee"]'), bouton: (document.querySelector('#donnees .pf-prof') || {}).textContent || '' }));
            plus = v.length === 2 && /^Méthode ELS/.test(v[0].methode) && /Bloqué/.test(v[0].texte) && !['p', 'f'].includes(v[0].niveau) && /Bords des semelles à saisir/.test(v[0].texte)
              && /^Eurocode 3/.test(v[1].methode) && v[1].taux > 0 && r.vals.join() === '300,30,540,15,200,30,6' && /h = t₁ \+ h_?w \+ t₂ = 600\s?mm/.test(r.aide) && /EN 10025-2/.test(r.aide)
              && !r.case_ && r.bouton.includes(PRS_NOM) && /181,3\s?kg\/m/.test(r.bouton);
            detail = JSON.stringify({ v: v.map((x) => [x.methode, x.niveau, x.texte.slice(0, 60)]), r });
            // la vue « Section » : le croquis coté du PRS, comme l'œil le voit — sa taille LUE, G et C écrits, rien hors du dessin
            // ni l'un sur l'autre
            await g.click('#vues [data-vue="section"]');
            await g.waitForTimeout(250);
            const ds = await dessinB(g);
            verif('barres · PRS : la vue « Section » est le croquis coté du PRS — visible à sa taille (lue : 400 × 300 au moins), « G » et « C » écrits, la cote h = 600, aucun texte hors du dessin ni sur un autre',
              !!ds && ds.dedans && ds.l >= 400 && ds.h >= 300 && !ds.hors.length && !ds.dessus.length && ['G', 'C', 'h = 600'].every((t) => ds.textes.includes(t)),
              JSON.stringify({ ...ds, textes: ds ? ds.textes.slice(0, 12) : null }).slice(0, 500));
            await g.screenshot({ path: path.join(OUT, 'site_barres_prs_section_pc.png') });
            await g.click('#vues [data-vue="barre"]');
            await g.waitForTimeout(150);
          } else if (quoi === 'prs_bords') {
            // (intégration de la vague 1 — le harnais suit : écrit sans être lancé) le PRS-B est MONOSYMÉTRIQUE : le déversement de
            // la méthode ELS y est hors domaine (lot B, alerte « prs_mono ») — un taux calculé et montré, sa puce « à vérifier »,
            // jamais verte
            // (mise à jour 1, § 1.4 — le harnais suit : la couleur est celle de la CARTE — « inc » pour tout ce qui est à vérifier —, son
            // en-tête dit le mot)
            plus = v.length === 2 && /^Méthode ELS/.test(v[0].methode) && v[0].taux > 0 && v[0].niveau === 'c' && /^ELS\s?(À vérifier|Hors domaine)/.test(v[0].texte)
              && v[1].taux > 0;
            detail = JSON.stringify(v.map((x) => [x.methode, x.taux, x.niveau]));
          } else if (quoi === 'prs_garde') {
            const r = await g.evaluate(() => { let c = null; try { c = JSON.parse(localStorage.getItem('stab.carnets.v1')); } catch (e) { /* vide */ }
              return { garde: ((c && c.modules && c.modules.profil) || []).map((x) => x.nom), retirer: !!document.querySelector('#donnees [data-chemin="carnet/retirer"]') }; });
            plus = dit.vu && !dit.erreur && /enregistré dans la bibliothèque/.test(dit.texte) && r.garde.join() === PRS_NOM && r.retirer;
            detail = JSON.stringify({ dit, r });
          }
          verif(`barres · PRS : ${nom} — la page dit ce que dit le témoin${quoi ? `, et ${({ prs: '« PRS » choisi, sept champs en trois lignes « b × t » (b₁ t₁ | h_w t_w a | b₂ t₂)',
            prs_bloque: 'la méthode ELS « Bloqué » (puce non verte, « Bords des semelles à saisir »), l\'Eurocode 3 a son taux ; chaque valeur relue dans son champ, h = 600 mm et EN 10025-2 dits, pas de case « soudée équivalente » (monosymétrique) ; le bouton : le nom et 181,3 kg/m',
            prs_bords: 'la méthode ELS a son taux, sa puce « à vérifier » (PRS monosymétrique : déversement hors domaine), jamais verte', prs_garde: 'le message le dit, la bibliothèque de ce navigateur garde le PRS, le bouton dit « Retirer de la bibliothèque »' })[quoi]}` : ''}`,
            par.ok && plus, [par.detail, detail].filter(Boolean).join(' · ').slice(0, 600));
        }
        // la page RECHARGÉE : la note rouvre le PRS ; son sélecteur est la bibliothèque — le PRS y est, retenu (✓), sans ★
        await g.reload();
        await pretEcran(g);
        await calmeB(g);
        const nomP = await g.$eval('#resultat .prof[data-pk="profil"] > span:not(.leger)', (x) => x.textContent.trim()).catch(() => null);
        await g.click('#resultat .prof[data-pk="profil"]');
        await g.waitForSelector('.flyout.on.picker .pk-row', { timeout: 60000 }).catch(() => {});
        const selP = await g.evaluate(() => { const rows = [...document.querySelectorAll('.flyout.on.picker .pk-row')];
          return { noms: rows.map((r) => r.dataset.choix), cur: rows.filter((r) => r.classList.contains('cur')).map((r) => r.dataset.choix), opt: rows.filter((r) => r.classList.contains('opt')).length,
            pastilles: rows.filter((r) => r.querySelector('.chip')).length, pied: ((document.querySelector('.flyout.on.picker .fl-foot') || {}).textContent || '').replace(/\s+/g, ' ') }; });
        verif('barres · PRS : la page RECHARGÉE rouvre le PRS ; son sélecteur est la BIBLIOTHÈQUE de ce navigateur — le PRS enregistré y est, retenu (✓), avec sa pastille, sans ★',
          nomP === PRS_NOM && selP.noms.join() === PRS_NOM && selP.cur.join() === PRS_NOM && selP.opt === 0 && selP.pastilles === 1 && !/plus léger/.test(selP.pied), JSON.stringify({ nomP, selP }));
        await g.screenshot({ path: path.join(OUT, 'site_barres_prs_bibliotheque_pc.png') });
        await g.keyboard.press('Escape');
        await g.waitForTimeout(150);
        verif('barres : aucune erreur JavaScript', !g.erreurs.length, g.erreurs.join(' | ').slice(0, 300));
      } catch (e) { verif('barres : le parcours va au bout', false, String(e.message).split('\n')[0]); }
      await c.close();
    }
    // ---- les trois formats, pour trois barres plus chargées que la neuve
    const CONFIGS_B = [
      ['ponctuelle', [['', 'ch', 'cas/1/charges/+', 'P', 'clic']]],
      // (lot 4) une charge de 150 kN à mi-portée : un raidisseur, la ligne « Âme » sous les verdicts, la rubrique Appuis remplie
      // (lot B, B4 : la longueur d'appui de la charge est SAISIE, 0 mm — non saisie, sa décision serait impossible, « s_s à
      //  saisir », et il n'y aurait plus de plats à lire)
      ['raidisseur', [['', 'ch', 'cas/0/charges/+', 'P', 'clic'], ['', 'ch', 'cas/0/charges/1/v', '150', 'champ'], ['', 'ch', 'cas/0/charges/1/ss', '0', 'champ'],
        ['', 'ap', 'appuis/ss', '100', 'champ'], ['', 'ap', 'appuis/c', '50', 'champ']]],
      ['continue', [['', 'ba', 'modele', 'continue', 'menu'], ['', 'ba', 'travees/+', '1', 'clic'], ['', 'ch', 'cas/1/charges/+', 'P', 'clic'], ['', 'ch', 'cas/+', '1', 'clic']]],
      // (lot C, C4) une continue à charges de NIVEAUX DIFFÉRENTS (une ponctuelle suspendue à la semelle basse : le geste « niveau » d'une
      // charge est celui de C3, cas/i/charges/j/niveau) et son maintien sur la semelle basse : le dessin peint le signe de chaque
      // niveau (▲ ● ▼, des formes, lisibles en noir et blanc) et sa légende en mots ; rien hors du dessin, rien l'un sur l'autre.
      // (reprise) Ce geste N'EXISTE PAS sur lotC-resultats seule : il est livré par C3 (lotC-saisie dd10436 : profil_saisie._charge,
      // C.segments(["cas", i, "charges", j, "niveau"], …, NIVEAUX_CHARGE) → data-chemin="cas/0/charges/1/niveau", data-valeur="bas" ;
      // profil._appliquer l'accepte). Vérifié sur la fusion C3 + C4 (routeur) : les quatre gestes trouvent leur élément, la charge
      // prend niveau « bas », la légende dit les trois niveaux, 5 signes ▲ ▼. À lancer APRÈS la fusion de C3 (ordre C3 → C4 → C5).
      ['niveaux', [['', 'ba', 'modele', 'continue', 'menu'], ['', 'ch', 'cas/0/charges/+', 'P', 'clic'], ['', 'ch', 'cas/0/charges/1/niveau', 'bas', 'clic'],
        ['', 'mt', 'maintiens/0/genre', 'bas', 'menu']]],
      ['efforts', [['', 'ba', 'mode', 'efforts', 'clic'], ['', 'ef', 'efforts/elu/N', '100', 'champ'], ['', 'ef', 'efforts/elu/My', '40', 'champ'], ['', 'ef', 'efforts/elu/Vz', '30', 'champ'],
        ['', 'ef', 'efforts/service/N', '70', 'champ'], ['', 'ef', 'efforts/service/My', '28', 'champ'], ['', 'ef', 'efforts/service/Vz', '21', 'champ']]],
      // (lot C, C6) le PRS-B saisi dans la rubrique « Barre » (les gestes du parcours, sans les bords : la méthode ELS « Bloqué »)
      ['prs', GESTES_PRS.slice(0, 8).map(([, rub, chemin, valeur, geste]) => ['', rub, chemin, valeur, geste])],
    ];
    for (const [fmt, w, h, tel] of [['pc', 1440, 900, false], ['tab1024', 1024, 768, false], ['iphone13', 390, 844, true]]) {
      const cx = await b.newContext({ viewport: { width: w, height: h }, deviceScaleFactor: 2, isMobile: tel, hasTouch: tel });
      const pg = await cx.newPage();
      pg.erreurs = [];
      pg.on('pageerror', (e) => pg.erreurs.push(e.message));
      pg.on('console', (m) => { if (m.type() === 'error') pg.erreurs.push(m.text().slice(0, 300)); });
      // ce que l'œil voit de l'écran tel qu'il est : débordement, noms coupés, valeurs coupées dans leur champ, cibles trop
      // petites pour le doigt, champs sous 16 px au téléphone
      const etatB = () => pg.evaluate(([tel, VIS]) => {
        const vis = (e) => e.checkVisibility(VIS);
        const large = (e) => { const r = document.createRange(); r.selectNodeContents(e); return r.getBoundingClientRect().width; };
        const coupes = [...document.querySelectorAll('.prof > span:not(.leger), .el .l1 b, #resultat .et-bloc-t .n, #resultat .et-bloc-t .e, .row > label > span:not(.sym), '
          + '.row2 > label > span, .seg button, .et-add, #donnees .sechd .tt, .mtabs button, #vues button')]
          .filter(vis).filter((e) => e.scrollWidth > e.clientWidth + 1 || large(e) > e.getBoundingClientRect().width + 0.01).map((e) => e.textContent.trim().slice(0, 40));
        const champs = [...document.querySelectorAll('#donnees .field input:not([type=checkbox])')].filter(vis).filter((e) => e.scrollWidth > e.clientWidth + 1).map((e) => `${e.dataset.chemin} « ${e.value} »`);
        const petites = [];
        if (tel || innerWidth < 1200) {
          for (const e of document.querySelectorAll('.top button, .top .btn, .mtop button, .mtabs button, .ctool button, .phead button, #donnees button, #resultat button, #resultat .el, .mbar .btn')) {
            if (!vis(e)) continue;
            const r = e.getBoundingClientRect();
            if (r.width >= 1 && Math.min(r.width, r.height) < 43.5) petites.push(`${(e.className || e.tagName).toString().split(' ')[0]} « ${(e.textContent || e.title || '').trim().slice(0, 16)} » ${Math.round(r.width)}×${Math.round(r.height)}`);
          }
        }
        const petits = tel ? [...document.querySelectorAll('#donnees input:not([type=checkbox]), #donnees select, .panel.left .phead input')].filter(vis)
          .filter((e) => parseFloat(getComputedStyle(e).fontSize) < 16).map((e) => `${e.dataset.chemin} ${getComputedStyle(e).fontSize}`) : [];
        return { deborde: document.documentElement.scrollWidth > innerWidth, coupes, champs, petites, petits };
      }, [tel, VIS]);
      for (const [cfg, gestes] of CONFIGS_B) {
        try {
          await pretEcran(pg, { apres: await ouvrir(pg, `${BASE}/${PAGE_B}?${new URLSearchParams({ nom: `Barres ${cfg}`, chantier: 'Formats' })}`) });
          await calmeB(pg);
          if (tel) { await pg.click('.mtabs [data-onglet="donnees"]'); await pg.waitForTimeout(200); }
          for (const G of gestes) await gesteB(pg, G);
          await pg.waitForTimeout(200);
          // chaque rubrique des données, ouverte l'une après l'autre (l'accordéon n'en montre qu'une)
          const fautes = [];
          const noter = (ou, m) => { for (const k of ['coupes', 'champs', 'petites', 'petits']) if (m[k].length) fautes.push(`${ou} · ${k} : ${m[k].join(', ')}`); if (m.deborde) fautes.push(`${ou} : la page déborde`); };
          const rubs = await pg.$$eval('#donnees .sec[data-sec]', (e) => e.map((x) => x.dataset.sec));
          for (const k of rubs) {
            await ouvrirRubB(pg, k);
            noter(`rubrique ${k}`, await etatB());
            if (tel) await pg.screenshot({ path: path.join(OUT, `site_barres_${cfg}_${fmt}_donnees_${k}.png`) });
          }
          await ouvrirRubB(pg, rubs[1]);
          if (tel) {
            for (const o of ['dessin', 'resultat']) {
              await pg.click(`.mtabs [data-onglet="${o}"]`);
              await pg.waitForTimeout(250);
              noter(`onglet ${o}`, await etatB());
              await pg.screenshot({ path: path.join(OUT, `site_barres_${cfg}_${fmt}_${o}.png`) });
            }
            await pg.click('.mtabs [data-onglet="dessin"]');
            await pg.waitForTimeout(250);
          } else {
            await pg.screenshot({ path: path.join(OUT, `site_barres_${cfg}_${fmt}.png`) });
          }
          verif(`barres ${cfg} · ${fmt} : dans chaque rubrique${tel ? ' et chaque onglet' : ''}, rien ne déborde, aucun nom coupé, chaque valeur saisie se lit en entier dans son champ${tel || w < 1200 ? ', chaque bouton vu à 44 px au doigt' : ''}${tel ? ', chaque champ en 16 px' : ''} (${rubs.join(', ')})`,
            rubs.length === (cfg === 'efforts' ? 4 : 5) && !fautes.length, fautes.join(' | ').slice(0, 600));
          const dv = await dessinB(pg);
          verif(`barres ${cfg} · ${fmt} : le dessin est visible à sa taille (${tel ? '300 px de large au moins au téléphone' : '400 × 250 au moins'}), dans l'écran, chacun de ses textes dans le dessin et aucun sur un autre`,
            !!dv && dv.dedans && !dv.hors.length && !dv.dessus.length && (tel ? dv.l >= 300 : dv.l >= 400 && dv.h >= 250), JSON.stringify({ ...dv, textes: dv ? dv.textes.length : 0 }).slice(0, 400));
          // (mise à jour 1, étape 2) la vue « Contraintes », là où une vérification rend sa section : le dessin vu comme l'œil le voit — à sa
          // taille, dans l'écran, chacun de ses textes dans le dessin et aucun sur un autre ; puis la vue d'avant est rendue
          const vueC = await pg.$('#vues [data-vue="contraintes"]');
          if (vueC) {
            const avantVue = await pg.$eval('#vues [data-vue].on', (x) => x.dataset.vue).catch(() => null);
            await vueC.click();
            await pg.waitForTimeout(250);
            const dc = await dessinB(pg);
            verif(`barres ${cfg} · ${fmt} : la vue « Contraintes » est un dessin visible à sa taille (${tel ? '300 px de large au moins au téléphone' : '400 px de large au moins'}), dans l'écran, chacun de ses textes dans le dessin et aucun sur un autre`,
              !!dc && dc.dedans && !dc.hors.length && !dc.dessus.length && (tel ? dc.l >= 300 : dc.l >= 400) && dc.textes.length >= 6,
              JSON.stringify({ ...dc, textes: dc ? dc.textes.length : 0 }).slice(0, 400));
            await pg.screenshot({ path: path.join(OUT, `site_barres_${cfg}_${fmt}_contraintes.png`) });
            if (avantVue) { await pg.click(`#vues [data-vue="${avantVue}"]`); await pg.waitForTimeout(200); }
          }
          if (cfg === 'prs') {
            // (lot C, C6) la vue « Section » d'un PRS : le croquis coté, sa taille LUE, G et C écrits, rien hors du dessin ni l'un sur l'autre
            await pg.click('#vues [data-vue="section"]');
            await pg.waitForTimeout(250);
            const ds = await dessinB(pg);
            verif(`barres prs · ${fmt} : la vue « Section » est le croquis coté du PRS — visible à sa taille (lue : ${tel ? '300 px de large au moins' : '400 × 300 au moins'}), « G » et « C » écrits, aucun texte hors du dessin ni sur un autre`,
              !!ds && ds.dedans && !ds.hors.length && !ds.dessus.length && (tel ? ds.l >= 300 : ds.l >= 400 && ds.h >= 300) && ds.textes.includes('G') && ds.textes.includes('C'),
              JSON.stringify({ ...ds, textes: ds ? ds.textes.length : 0 }).slice(0, 400));
            await pg.screenshot({ path: path.join(OUT, `site_barres_prs_section_${fmt}.png`) });
            await pg.click('#vues [data-vue="barre"]');
            await pg.waitForTimeout(150);
          }
          if (cfg === 'niveaux') {
            // (lot C, C4) les niveaux mêlés se lisent au dessin : la légende en mots (semelle haute, centre, semelle basse) et le signe
            // de chaque niveau, des FORMES dessinées (▲ ▼ : des triangles de la couleur des charges) — taille lue
            const nv = await pg.evaluate((VIS) => { const d = [...document.querySelectorAll('.view.on .draw')].find((e) => e.checkVisibility(VIS)); const svg = d && d.querySelector(':scope > svg');
              if (!svg) return null; const signes = [...svg.querySelectorAll('path[fill="#9C3341"]')].filter((x) => /l3\.6 -?6\.4h-7\.2z/.test(x.getAttribute('d') || ''))
                .map((x) => { const r = x.getBoundingClientRect(); return Math.round(r.width * 10) / 10; });
              return { mots: [...svg.querySelectorAll('text')].map((t) => t.textContent.trim()), signes }; }, VIS);
            verif(`barres niveaux · ${fmt} : la continue à charges de niveaux différents — la légende dit les trois niveaux en mots, le signe de chaque charge est une forme dessinée et vue (taille lue)`,
              !!nv && ['semelle haute', 'centre de cisaillement', 'semelle basse'].every((t) => nv.mots.includes(t)) && nv.signes.length >= 3 && nv.signes.every((w_) => w_ >= 3),
              JSON.stringify(nv).slice(0, 400));
          }
          const vs = await verdictsB(pg).catch(() => []);
          if (tel) { await pg.click('.mtabs [data-onglet="resultat"]'); await pg.waitForTimeout(250); }
          const vr = await verdictsB(pg);
          // (lot C, C6) le PRS aux bords non saisis : la méthode ELS « Bloqué », sa puce jamais verte ; l'Eurocode 3 a son taux
          verif(`barres ${cfg} · ${fmt} : une carte par méthode, ${cfg === 'prs' ? 'la méthode ELS « Bloqué » (non verte : bords non saisis), l\'Eurocode 3 avec son taux' : 'chacune avec son taux'}`,
            cfg === 'prs' ? vr.length === 2 && /Bloqué/.test(vr[0].texte) && !['p', 'f'].includes(vr[0].niveau) && vr[1].taux > 0 : vr.length === 2 && vr.every((x) => x.taux > 0),
            JSON.stringify(vr.map((x) => [x.methode, x.taux, x.niveau])) + (tel ? ` (onglet dessin : ${vs.length})` : ''));
          // ce que l'âme demande se LIT dans SA carte : la ligne de chaque lieu qui demande quelque chose, entière, dans l'écran,
          // à 44 px au doigt — et, pour « raidisseur », la ligne du lieu avec ses plats. (lot B, B4) les appuis d'une barre neuve
          // n'ont ni s_s ni c : leur décision est impossible ; « continue » a aussi la charge à 9,00 m sans maintien ; « efforts »
          // n'a aucun appui posé ; « niveaux » et « prs » tiennent à la borne. (mise à jour 1, § 1.4 — le harnais suit : la ligne
          // « Âme » sous les verdicts est partie avec eux ; elle ne doit plus paraître)
          const LIGNES_AME = {
            ponctuelle: [new RegExp(`^Appui A.*décision impossible : ${AME_NEUVE_MANQUE}`), new RegExp(`^Appui B.*décision impossible : ${AME_NEUVE_MANQUE}`)],
            raidisseur: [/^Charge à 3,00 m.*2 plats 70 × 8 mm/],
            continue: [new RegExp(`^Appui A.*décision impossible : ${AME_NEUVE_MANQUE}`), new RegExp(`^Appui D.*décision impossible : ${AME_NEUVE_MANQUE}`),
              new RegExp(`^Charge à 9,00 m.*${AME_SANS_MAINTIEN} ; ajouter un maintien \\(À VÉRIFIER\\)`)],
            efforts: null, niveaux: null, prs: null,
          }[cfg];
          const a = await pg.evaluate((VIS) => { const bande = document.querySelector('#resultat .pf-vame'); const raid = document.querySelector('#resultat .pf-raid');
            const bl = [...document.querySelectorAll('#resultat .et-bloc[data-theme]')].find((x) => /Âme et raidisseurs/.test((x.querySelector('.et-bloc-t .n') || {}).textContent || ''));
            const lignes = bl ? [...bl.querySelectorAll('.el.vc')].filter((x) => x.checkVisibility(VIS)).map((x) => { const r = x.getBoundingClientRect();
              return { texte: x.textContent.replace(/\s+/g, ' ').trim(), h: Math.round(r.height), dedans: r.left >= -0.5 && r.right <= innerWidth + 0.5,
                coupe: [...x.querySelectorAll('.l1 b, .cmp')].some((e) => e.scrollWidth > e.clientWidth + 1) }; }) : [];
            return { bande: !!bande && bande.checkVisibility(VIS), lignes, plats: raid && raid.checkVisibility(VIS) ? raid.textContent.trim() : null }; }, VIS);
          if (cfg === 'raidisseur') {
            // (lot C, C4 — brief § 15.4) la ligne du lieu ouvre sa fenêtre ; en tête, le tableau AVANT/APRÈS (grandeur · sans · avec) et
            // le rappel sur τ — lus comme l'œil les voit : dans l'écran, aucune case coupée, la police lue (390 px compris)
            await pg.click('#resultat .el.vc:has(.pf-raid)');
            await pg.waitForSelector('.flyout.on.calcul', { timeout: 10000 }).catch(() => {});
            await pg.waitForTimeout(250);
            const av = await pg.evaluate((VIS) => { const t = document.querySelector('.flyout.on.calcul .pf-avap'); if (!t || !t.checkVisibility(VIS)) return null; const r = t.getBoundingClientRect();
              const cases = [...t.children];
              return { l: Math.round(r.width), dedans: r.left >= -0.5 && r.right <= innerWidth + 0.5, coupees: cases.filter((c) => c.scrollWidth > c.clientWidth + 1).map((c) => c.textContent.trim().slice(0, 20)),
                police: Math.min(...cases.map((c) => parseFloat(getComputedStyle(c).fontSize))), texte: t.textContent.replace(/\s+/g, ' '),
                rappel: ((document.querySelector('.flyout.on.calcul .pf-rappel') || {}).textContent || '').trim() }; }, VIS);
            verif(`barres raidisseur · ${fmt} : la fenêtre du lieu raidi s'ouvre sur le tableau avant/après — grandeur · sans raidisseur · 2 plats 70 × 8 mm, F_Rd, η₂, N_b,Rd, contact ; dans l'écran, aucune case coupée, police lue ≥ 10 px ; le rappel sur τ en une ligne`,
              !!av && av.dedans && !av.coupees.length && av.police >= 10 && /Sans raidisseur/i.test(av.texte) && /2 plats 70 × 8 mm/.test(av.texte) && /N\s?b,Rd/.test(av.texte)
              && /contact/.test(av.texte) && /ne réduit pas τ/.test(av.rappel), JSON.stringify(av).slice(0, 400));
            await pg.screenshot({ path: path.join(OUT, `site_barres_raidisseur_avant_apres_${fmt}.png`) });
            await pg.keyboard.press('Escape');
            await pg.waitForTimeout(150);
          }
          if (cfg === 'ponctuelle') {
            // (lot C, C4 — reprise) la fenêtre des ÉCARTS AVEC LES CLASSEURS aux trois formats : UNE colonne de texte qui passe à la
            // ligne (la correction, « Joue sur : … » dessous ; « flexion composée » débordait de sa pastille de 50 px à 390 px) — lue
            // comme l'œil la voit : dans l'écran, aucune case coupée (la largeur du TEXTE lue, pas celle de la case)
            await pg.click('#resultat .el.vc[data-calcul="ecarts"]');
            await pg.waitForSelector('.flyout.on.calcul', { timeout: 10000 }).catch(() => {});
            await pg.waitForTimeout(250);
            const ec = await pg.evaluate((VIS) => { const x = document.querySelector('.flyout.on.calcul'); if (!x || !x.checkVisibility(VIS) || x.id !== 'ck-ecarts') return null;
              const r = x.getBoundingClientRect(); const lu = (e) => { const g = document.createRange(); g.selectNodeContents(e); return g.getBoundingClientRect(); };
              const cases = [...x.querySelectorAll('.vtab th, .vtab td, .vtab td.nm > span')].filter((e) => e.checkVisibility(VIS) && e.textContent.trim());
              return { dedans: r.left >= -0.5 && r.right <= innerWidth + 0.5, cases: cases.length,
                coupees: cases.filter((e) => { const b = e.getBoundingClientRect(); const t = lu(e); return e.scrollWidth > e.clientWidth + 1 || t.right > Math.min(b.right, innerWidth) + 0.5 || t.left < -0.5; })
                  .map((e) => e.textContent.trim().slice(0, 40)),
                lignes: [...x.querySelectorAll('.vtab tbody td.nm')].filter((e) => e.checkVisibility(VIS)).map((e) => e.textContent.replace(/\s+/g, ' ').trim()) }; }, VIS);
            verif(`barres ponctuelle · ${fmt} : la fenêtre des écarts avec les classeurs — une ligne, la correction « axe faible », « Joue sur : déversement » dessous ; dans l'écran, aucune case coupée`,
              !!ec && ec.dedans && !ec.coupees.length && ec.lignes.length === 1 && /axe faible/.test(ec.lignes[0]) && /Joue sur : déversement$/.test(ec.lignes[0]), JSON.stringify(ec).slice(0, 400));
            await pg.screenshot({ path: path.join(OUT, `site_barres_ecarts_${fmt}.png`) });
            await pg.keyboard.press('Escape');
            await pg.waitForTimeout(150);
          }
          const vues_ = LIGNES_AME ? LIGNES_AME.map((re) => a.lignes.find((l) => re.test(l.texte))) : [];
          verif(`barres ${cfg} · ${fmt} : ${LIGNES_AME ? `ce que l'âme demande se lit dans sa carte — la ligne de chaque lieu, entière, dans l'écran${tel || w < 1200 ? ', à 44 px au doigt' : ''}${cfg === 'raidisseur'
            ? ' (« Charge à 3,00 m … 2 plats 70 × 8 mm ») ; la ligne du lieu nomme ses plats' : ' (« décision impossible : s s à saisir … »)'}` : 'rien à demander pour l\'âme'} ; plus de ligne « Âme » au-dessus des cartes`,
            !a.bande && (LIGNES_AME ? vues_.every((l) => !!l && l.dedans && !l.coupe && (tel || w < 1200 ? l.h >= 43.5 : l.h >= 24))
              && (cfg !== 'raidisseur' || a.plats === '2 plats 70 × 8 mm') : true),
            JSON.stringify(a).slice(0, 600));
        } catch (e) { verif(`barres ${cfg} · ${fmt} : le parcours va au bout`, false, String(e.message).split('\n')[0]); }
      }
      verif(`barres · ${fmt} : aucune erreur JavaScript`, !pg.erreurs.length, pg.erreurs.join(' | ').slice(0, 300));
      await cx.close();
    }
  }

  // ---------------------------------------------------------------- les ASSEMBLAGES : ce que le lot B y a changé (17/11/2026)
  // (brief v12 § 19.1 points 3 et 4 — B5 485826f, ee7e1dc, 38c8db4, 156170e) Aux trois formats (R1), dans des notes neuves :
  //  - le PIED DE POTEAU en vérification complète : un contrôle d'ancrage hors périmètre EC3 au-delà de 100 % (le béton
  //    d'ancrage, 107,7 %) le fait passer « À vérifier » — la pastille du verdict, celle de l'en-tête et la bande du bloc en
  //    ORANGE (lues : leurs couleurs sont --vrf et --vrf-fond), la raison dans le verdict, dite UNE fois dans le résultat,
  //    sans la phrase « en information, hors verdict » ; en calcul manuel, N_Ed = 1 770 kN : « appui fjd à 107,4 %, hors
  //    calcul manuel » ;
  //  - le PLAT D'ÂME (poutre–poutre) : l'avis « Ductilité non assurée » se lit (tp = 10 mm > 0,42·d = 8,4 mm, plat S355, et
  //    la référence de l'étude SCI).
  // (25/11/2026) LA REVUE DE L'ÉCRAN demandée par le propriétaire, sur sa capture (doubles cornières, HEA 300 sur HEA 400,
  // V_Ed = 200 kN), aux trois formats (R1) — le harnais SUIT (il passait en « mode prédimensionnement », qui n'existe plus) :
  //  - la toile ne porte que les DESSINS (Élévation, Plan, Droite) — ni Prédim, ni Note, ni Méthode, ni Validation ;
  //  - les rubriques : Assemblage · Poutres (avec le grugeage) · Cornières · Boulons · Efforts ELU · Options ; plus de bascule
  //    de mode ; l'option « Afficher les taux (%) dans la note de calcul » dans « Options » ;
  //  - plus de cadre au pied du résultat (nom du module, code couleur, « Module à vérifier ») ;
  //  - le bloc « Prédimensionnement » du résultat : « Proposer » ouvre des solutions VÉRIFIÉES par le calcul complet (là où
  //    l'ancien écran disait « AUCUNE combinaison ») ; un clic en recopie une : « Conforme » ; les lignes se lisent en entier,
  //    dans l'écran ; le plat d'âme à 30 kN : la première solution est un M20 (la ductilité tenue), haute de 0,6·h ;
  //  - sans solution (platine d'about, V = 400 kN) : l'écran dit que ce sont les PROFILÉS, et quoi changer ;
  //  - au PC, la note PDF « sans les taux » : plus un pourcentage de résultat, les verdicts restent.
  //  - (03/12/2026) le JOINT PAR ÉCLISSES, huitième configuration : menu, vues, rubriques, résultat, dessin et ses cibles, vue
  //    « Efforts » qui suit la combinaison choisie, cote tapée, « À corriger » (solution, retouche), note PDF au PC.
  //   filtre « assemblages » ; « module:assemblages » le rejoue aussi (après le contrôle commun).
  if (!FILTRE || FILTRE === 'assemblages' || FILTRE === 'module:assemblages') {
    await p.goto(`${BASE}/`);
    const PAGE_A = (await p.evaluate(async () => (await import('./js/modules.js')).MODULES)).assemblages.page;
    const VIS_A = { visibilityProperty: true, opacityProperty: true };
    const COMPLET = 'Vérification complète EN 1993-1-8 + EN 1992-4 (grille régulière)', MANUEL = 'Calcul manuel de la platine (boulons et éléments libres)';
    for (const [fmt, w, h, tel] of [['pc', 1440, 900, false], ['tab1024', 1024, 768, false], ['iphone13', 390, 844, true]]) {
      const cx = await b.newContext({ viewport: { width: w, height: h }, deviceScaleFactor: 2, isMobile: tel, hasTouch: tel || fmt === 'tab1024', acceptDownloads: true, locale: 'fr-BE' });
      const pg = await cx.newPage();
      pg.erreurs = [];
      pg.on('pageerror', (e) => pg.erreurs.push(e.message));
      pg.on('console', (m) => { if (m.type() === 'error') pg.erreurs.push(m.text().slice(0, 300)); });
      const calmeA = async () => { await pg.waitForTimeout(120); await pg.waitForFunction(() => !document.querySelector('.calcule.on'), null, { timeout: 60000 }); await pg.waitForTimeout(120); };
      const onglet = async (o) => { if (tel) { await pg.click(`.mtabs [data-onglet="${o}"]`); await pg.waitForTimeout(200); } };
      const neuveA = async (nom) => { await pretEcran(pg, { apres: await ouvrir(pg, `${BASE}/${PAGE_A}?${new URLSearchParams({ nom, chantier: 'Essai lot B' })}`) }); await calmeA(); };
      // la rubrique qui porte un champ, ouverte d'abord (l'accordéon n'en montre qu'une), puis le menu, le bouton ou le champ
      const rubriqueDe = async (sel) => {
        const k = await pg.$eval(sel, (e) => { const s = e.closest('#donnees .sec[data-sec]'); return s && !s.classList.contains('open') ? s.dataset.sec : null; });
        if (k) { await pg.click(`#donnees .sec[data-sec="${k}"] > .sechd`); await pg.waitForTimeout(160); }
      };
      const menuA = async (sel, v) => { await onglet('donnees'); await rubriqueDe(sel); await pg.selectOption(sel, v); await calmeA(); };
      const boutonA = async (sel) => { await onglet('donnees'); await rubriqueDe(sel); await pg.click(sel); await calmeA(); };
      const champA = async (sel, v) => { await onglet('donnees'); await rubriqueDe(sel); await pg.fill(sel, v); await pg.press(sel, 'Enter'); await calmeA(); };
      // ce que l'œil voit du résultat (au téléphone, l'onglet Résultat) : l'absence de gros taux, le bloc « À corriger », la pastille de
      // l'en-tête (le statut au PC et à la tablette, la pastille du téléphone), le bloc des vérifications et la couleur de sa
      // bande, les messages visibles, le texte entier ; les couleurs de référence lues sur la feuille (--vrf, --vrf-fond)
      const lireA = async () => {
        await onglet('resultat');
        const r = await pg.evaluate((VIS) => {
          const net = (t) => String(t || '').replace(/\s+/g, ' ').trim();
          const vu = (e) => !!e && e.checkVisibility(VIS);
          const sonde = (v) => { const e = document.createElement('i'); e.style.backgroundColor = `var(${v})`; document.body.append(e); const c = getComputedStyle(e).backgroundColor; e.remove(); return c; };
          const niv = (e) => [...e.classList].filter((k) => k.length === 1).join('');
          // (26/11/2026, le harnais SUIT : plus de gros taux en tête — « gros » doit rester faux ; un assemblage non vérifié
          //  s'ouvre sur le bloc « À corriger » : ses défauts, leurs retouches, la solution vérifiée)
          const bl = document.querySelector('#resultat .et-bloc[data-theme="0"]'), co = document.querySelector('#resultat .et-bloc.asm-corr');
          const hd = bl && bl.querySelector('.et-bloc-h'), res = document.getElementById('resultat').getBoundingClientRect();
          const st = [document.querySelector('#statut .status'), document.getElementById('chip-m')].find(vu);
          const dans = (e) => { const r = e.getBoundingClientRect(); return vu(e) && r.left >= res.left - 0.5 && r.right <= res.right + 0.5 && r.width > 20; };
          const bouton = (b) => ({ t: net(b.textContent), chemin: b.dataset.chemin || '', valeur: b.dataset.valeur || '', h: Math.round(b.getBoundingClientRect().height), dedans: dans(b) });
          return { gros: [...document.querySelectorAll('#resultat .chip.xl, #resultat .verdict .chip')].some(vu),
            entete: st ? { texte: net(st.textContent), niveau: niv(st), fond: getComputedStyle(st).backgroundColor } : null,
            bloc: vu(bl) ? { etat: net((bl.querySelector('.et-bloc-t .e') || {}).textContent), orange: bl.classList.contains('warn'), vert: bl.classList.contains('ok'),
              rouge: bl.classList.contains('nok'), fond: hd ? getComputedStyle(hd).backgroundColor : null } : null,
            corriger: vu(co) ? { etat: net((co.querySelector('.et-bloc-t .e') || {}).textContent), avant: !!bl && !!(co.compareDocumentPosition(bl) & Node.DOCUMENT_POSITION_FOLLOWING),
              defauts: [...co.querySelectorAll('.asm-def')].map((d) => ({ titre: net((d.querySelector('p b') || {}).textContent), rets: [...d.querySelectorAll('.asm-ret')].map(bouton) })),
              sols: [...co.querySelectorAll('.asm-sol')].map((x) => ({ mot: net((x.querySelector('.t .m') || {}).textContent), nom: net((x.querySelector('.t b') || {}).textContent),
                taux: net((x.querySelector('.t .pct') || {}).textContent), etoile: !!x.querySelector('.leger'), appliquer: bouton(x.querySelector('button[data-agir]')) })),
              aucune: net((co.querySelector('.asm-aucune') || {}).textContent), autres: net((co.querySelector('[data-pk="solution"]') || {}).textContent),
              profils: !!co.querySelector('[data-pk="profil_solution"]') && dans(co.querySelector('[data-pk="profil_solution"]')) } : null,
            predim: [...document.querySelectorAll('#resultat .et-bloc.asm-prop')].some(vu),
            msgs: [...document.querySelectorAll('#resultat .msg')].filter(vu).map((x) => net(x.textContent)),
            texte: net((document.querySelector('#resultat') || {}).textContent), vrf: sonde('--vrf'), vrfFond: sonde('--vrf-fond') };
        }, VIS_A);
        await onglet('donnees');
        return r;
      };
      const court = (a) => JSON.stringify({ ...a, texte: undefined }).slice(0, 700);
      try {
        // ---- le pied de poteau : vérification complète (note neuve), puis calcul manuel à 1 770 kN
        await neuveA(`Pied lot B · ${fmt}`);
        await menuA('#donnees select[data-chemin="type"]', 'platine_beton');
        await boutonA(`#donnees button[data-chemin="v/mode"][data-valeur="${COMPLET}"]`);
        const a1 = await lireA();
        // (26/11/2026, le harnais SUIT : la raison n'est plus dans un verdict de tête — c'est UN message « À vérifier — … »)
        verif(`assemblages · pied de poteau · ${fmt} : en vérification complète, la note neuve est « À VÉRIFIER », en ORANGE — la pastille de l'en-tête et la bande du bloc (« À vérifier · 56 % ») ; plus de gros taux en tête ; la raison dans UN message (« À vérifier — béton d'ancrage à 107,7 %, hors périmètre EC3 »), dite UNE fois, sans « en information, hors verdict »`,
          !a1.gros && a1.msgs.filter((x) => /^À vérifier — béton d'ancrage à 107,7 %, hors périmètre EC3$/.test(x)).length === 1
          && !!a1.entete && a1.entete.niveau === 'v' && a1.entete.fond === a1.vrf
          && !!a1.bloc && a1.bloc.orange && /^À vérifier · 56 %$/.test(a1.bloc.etat) && a1.bloc.fond === a1.vrfFond && !a1.corriger
          && (a1.texte.match(/107,7 %/g) || []).length === 1 && !/en information, hors verdict/i.test(a1.texte), court(a1));
        await onglet('resultat');
        await pg.screenshot({ path: path.join(OUT, `site_assemblages_pied_a_verifier_${fmt}.png`) });
        await onglet('donnees');
        await boutonA(`#donnees button[data-chemin="v/mode"][data-valeur="${MANUEL}"]`);
        await champA('#donnees input[data-chemin="v/N_Ed"]', '1770');
        const a2 = await lireA();
        verif(`assemblages · pied de poteau · ${fmt} : en calcul manuel, N_Ed = 1 770 kN — « À VÉRIFIER », en orange (« À vérifier · 100 % ») ; la raison dans un message (« À vérifier — appui fjd à 107,4 %, hors calcul manuel »)`,
          !a2.gros && a2.msgs.some((x) => /^À vérifier — appui fjd à 107,4 %, hors calcul manuel$/.test(x)) && !!a2.entete && a2.entete.niveau === 'v'
          && !!a2.bloc && a2.bloc.orange && /^À vérifier · 100 %$/.test(a2.bloc.etat), court(a2));
        // ---- le plat d'âme : l'avis de ductilité de la note neuve ; au PC, le prédimensionnement à 30 kN
        await neuveA(`Plat d'âme lot B · ${fmt}`);
        await menuA('#donnees select[data-chemin="type"]', 'plat_ame');
        const a3 = await lireA();
        verif(`assemblages · plat d'âme · ${fmt} : la note neuve dit l'avis de ductilité, visible — « Ductilité non assurée (recommandation) — tp = 10 mm > 0,42·d = 8,4 mm (plat S355) ; tw = 8,5 mm > 8,4 mm (poutre S355) ; … (étude SCI, …) » ; le bloc reste vert (« Conforme · … % »), sans gros taux en tête`,
          a3.msgs.some((x) => /^Ductilité non assurée \(recommandation\) — tp = 10 mm > 0,42·d = 8,4 mm \(plat S355\) ; tw = 8,5 mm > 8,4 mm \(poutre S355\) ; .*\(étude SCI, New Steel Construction, mai 2018\)$/.test(x))
          && !a3.gros && !!a3.bloc && a3.bloc.vert && /^Conforme · \d+ %$/.test(a3.bloc.etat) && !a3.corriger && a3.predim, court(a3));
        // ---- (25/11/2026) la revue de l'écran. « Proposer » : le sélecteur des solutions, tel que l'œil le voit
        const solutionsA = async () => {
          await onglet('resultat');
          await pg.click('#resultat .prof[data-pk="solution"]');
          await pg.waitForSelector('.flyout.on.picker#pk-solution', { timeout: 120000 });
          await pg.waitForTimeout(350);
          return pg.evaluate((VIS) => {
            const net = (t) => String(t || '').replace(/\s+/g, ' ').trim();
            const f = document.querySelector('.flyout.on.picker#pk-solution'), fr = f.getBoundingClientRect();
            const rows = [...f.querySelectorAll('.pk-row')].map((r) => {
              const q = r.getBoundingClientRect(), n = r.querySelector('.nm'), c = r.querySelector('.chip');
              return { nom: net(n.textContent), boulons: net(r.querySelector('.kg').textContent), taux: net(c.textContent), niveau: [...c.classList].filter((k) => k.length === 1).join(''),
                etoile: r.classList.contains('opt'), h: Math.round(q.height), detail: r.dataset.prop || '',
                entier: n.scrollWidth <= n.clientWidth + 1 && n.scrollHeight <= n.clientHeight + 1 && n.getBoundingClientRect().width > 60,
                dedans: r.checkVisibility(VIS) && q.left >= fr.left - 0.5 && q.right <= fr.right + 0.5 && q.top >= fr.top - 0.5 && q.bottom <= fr.bottom + 0.5 };
            });
            const a = f.querySelector('.asm-aucune'), ar = a ? a.getBoundingClientRect() : null;
            return { titre: net((f.querySelector('.fl-h b') || {}).textContent), sous: net((f.querySelector('.fl-h span') || {}).textContent), rows,
              aucune: a && a.checkVisibility(VIS) ? net(a.textContent) : '',
              aucuneEntier: !a || (a.scrollWidth <= a.clientWidth + 1 && ar.left >= fr.left - 0.5 && ar.right <= fr.right + 0.5 && ar.bottom <= fr.bottom + 0.5 && ar.height > 30),
              boite: fr.left >= -0.5 && fr.right <= innerWidth + 0.5 && fr.top >= -0.5 && fr.bottom <= innerHeight + 0.5 && fr.width >= 280,
              doigt: matchMedia('(pointer: coarse)').matches };
          }, VIS_A);
        };
        const fermerA = async () => { await pg.keyboard.press('Escape'); await pg.waitForTimeout(200); if (await pg.$('.flyout.on.picker')) { await pg.click('.flyout.on.picker [data-fermer]'); await pg.waitForTimeout(200); } };
        // ---- la capture du propriétaire : doubles cornières, HEA 300 sur HEA 400, V_Ed = 200 kN
        await neuveA(`Cornières revue · ${fmt}`);
        await menuA('#donnees select[data-chemin="type"]', 'doubles_cornieres');
        await champA('#donnees input[data-chemin="v/V_Ed"]', '200');
        const ec = await pg.evaluate(() => {
          const net = (t) => String(t || '').replace(/\s+/g, ' ').trim(), q = (x) => document.querySelector(x);
          const c = q('#donnees .sec[data-sec="op"] input[data-chemin="note_taux"]');
          return { vues: [...document.querySelectorAll('#vues button')].map((x) => net(x.textContent)),
            rubriques: [...document.querySelectorAll('#donnees .sec[data-sec]')].map((x) => `${x.dataset.sec}:${net((x.querySelector('.tt') || {}).textContent)}`),
            grugeage: !!q('#donnees .sec[data-sec="pt"] [data-chemin="v/d_nt"]') && !!q('#donnees .sec[data-sec="pt"] [data-chemin="v/l_n"]') && !q('#donnees .sec[data-sec="gr"]'),
            bascule: !!q('#donnees [data-chemin="v/mode_calc"]'), option: c ? c.checked : null, libelle: c ? net(c.closest('label').textContent) : '',
            plage: !!q('#donnees [data-chemin="v/pd_dmin"]') || !!q('#donnees [data-chemin="v/pd_dmax"]'), regles: ['eta_c', 'k_e1', 'k_p1', 'k_e2'].every((k) => !!q(`#donnees .sec[data-sec="op"] [data-chemin="v/${k}"]`)),
            pied: document.querySelectorAll('#resultat .pfoot, #resultat .legend, #resultat .et-verif').length,
            codeCouleur: /95\s?[–-]\s?100\s?%/.test(net(q('#resultat').textContent)) || /Module à vérifier/.test(net(q('#resultat').textContent)) };
        });
        verif(`assemblages · doubles cornières · ${fmt} : la toile ne porte que les dessins — « Élévation », « Plan », « Droite » (ni Prédim, ni Note, ni Méthode, ni Validation)`,
          JSON.stringify(ec.vues) === '["Élévation","Plan","Droite"]', JSON.stringify(ec.vues));
        verif(`assemblages · doubles cornières · ${fmt} : les rubriques — Assemblage · Poutres · Cornières · Boulons · Efforts ELU · Options ; le grugeage est dans « Poutres » ; plus de bascule de mode ; « Options » porte la case « Afficher les taux (%) dans la note de calcul », cochée, le taux cible et les pinces k·d0 — plus de plage de diamètres « Ø min – Ø max »`,
          JSON.stringify(ec.rubriques) === '["as:Assemblage","pt:Poutres","cn:Cornières","bo:Boulons","ef:Efforts ELU","op:Options"]' && ec.grugeage && !ec.bascule
          && ec.option === true && ec.libelle === 'Afficher les taux (%) dans la note de calcul' && !ec.plage && ec.regles, JSON.stringify(ec));
        verif(`assemblages · doubles cornières · ${fmt} : plus de cadre au pied du résultat — ni nom du module, ni code couleur (« 95–100 % »), ni « Module à vérifier »`,
          ec.pied === 0 && !ec.codeCouleur, JSON.stringify({ pied: ec.pied, codeCouleur: ec.codeCouleur }));
        const a5 = await lireA();
        const s1 = await solutionsA();
        await pg.screenshot({ path: path.join(OUT, `site_assemblages_solutions_${fmt}.png`) });
        // (26/11/2026, le harnais SUIT : non vérifié, le résultat s'ouvre sur « À corriger », qui PROPOSE la solution — « ça me dit
        //  que c'est pas bon : que ça me propose une solution bonne » ; le sélecteur s'ouvre par « Autres solutions », et il liste
        //  désormais TOUS les diamètres qui conviennent — le M12 aussi, hors de l'ancienne plage M16–M30)
        const k5 = a5.corriger || { sols: [], defauts: [] };
        verif(`assemblages · doubles cornières · ${fmt} : à V_Ed = 200 kN l'assemblage saisi est « Non conforme » (128 %), sans gros taux en tête ; le résultat s'ouvre sur « À corriger · résistance insuffisante », AVANT les vérifications : la solution conseillée ★ « 4×2 M16 · L150x90x10 » (89 %) puis « avec vos M20 » « 3×2 M20 · L150x150x12 » (100 %), chacune avec « Appliquer »${tel || fmt === 'tab1024' ? ' (44 px au doigt)' : ''}, dans la colonne ; « Autres solutions (1) »`,
          !a5.gros && !!a5.bloc && a5.bloc.rouge && /^Non conforme · 128\s?%$/.test(a5.bloc.etat) && !!a5.corriger && k5.avant && k5.etat === 'résistance insuffisante' && !k5.defauts.length && !a5.predim
          && k5.sols.length === 2 && k5.sols[0].mot === 'conseillée' && k5.sols[0].etoile && k5.sols[0].nom === '4×2 M16 · L150x90x10' && /^89\s?%$/.test(k5.sols[0].taux)
          && k5.sols[1].mot === 'avec vos M20' && !k5.sols[1].etoile && k5.sols[1].nom === '3×2 M20 · L150x150x12' && /^100\s?%$/.test(k5.sols[1].taux)
          && k5.sols.every((x) => x.appliquer.t === 'Appliquer' && x.appliquer.chemin === 'solution' && x.appliquer.valeur === x.nom && x.appliquer.dedans && (!(tel || fmt === 'tab1024') || x.appliquer.h >= 44))
          && k5.autres === 'Autres solutions (1)', JSON.stringify({ bloc: a5.bloc, corriger: a5.corriger }).slice(0, 900));
        verif(`assemblages · doubles cornières · ${fmt} : « Autres solutions » ouvre les « Solutions vérifiées » — une par diamètre qui convient, sans plage : « 4×2 M16 · L150x90x10 » (16 boulons, 89 %, conseillée ★), « 4×2 M12 · L100x100x8 » (24 boulons, 76 %) et « 3×2 M20 · L150x150x12 » (12 boulons, 100 %)`,
          s1.titre === 'Solutions vérifiées' && /efforts, profilés et niveaux gardés$/.test(s1.sous) && s1.rows.length === 3
          && s1.rows[0].nom === '4×2 M16 · L150x90x10' && s1.rows[0].boulons === '16' && /^89\s?%$/.test(s1.rows[0].taux) && s1.rows[0].niveau === 'p' && s1.rows[0].etoile
          && s1.rows[1].nom === '4×2 M12 · L100x100x8' && s1.rows[1].boulons === '24' && /^76\s?%$/.test(s1.rows[1].taux) && !s1.rows[1].etoile
          && s1.rows[2].nom === '3×2 M20 · L150x150x12' && s1.rows[2].boulons === '12' && /^100\s?%$/.test(s1.rows[2].taux) && !s1.rows[2].etoile && !s1.aucune
          && /au-dessus du taux cible$/.test(s1.rows[2].detail) && /^groupe S 4 × 2 · groupe P 4 × 1 par cornière · M16 8\.8 · 2 L150x90x10/.test(s1.rows[0].detail),
          JSON.stringify({ s1 }).slice(0, 900));
        verif(`assemblages · doubles cornières · ${fmt} : la fenêtre des solutions est dans l'écran, chaque nom se lit en entier sur UNE ligne, chaque ligne est dans la fenêtre${tel || fmt === 'tab1024' ? ', haute de 40 px au moins au doigt' : ''}`,
          s1.boite && s1.rows.every((x) => x.entier && x.dedans && (!s1.doigt || x.h >= 40)) && s1.doigt === (tel || fmt === 'tab1024'), JSON.stringify(s1).slice(0, 700));
        // (la fenêtre refermée, « Appliquer » de la solution conseillée, dans le bloc)
        await fermerA();
        await onglet('resultat');
        await pg.click('#resultat .asm-corr .asm-sol button[data-agir]');
        await calmeA();
        const a6 = await lireA();
        const apres = await pg.evaluate(() => { const v = (k) => { const e = document.querySelector(`#donnees [data-chemin="v/${k}"]`); return e ? e.value : null; };
          const seg = (k) => { const e = document.querySelector(`#donnees button.on[data-chemin="v/${k}"]`); return e ? e.dataset.valeur : null; };
          return { V: v('V_Ed'), n1S: v('n1S_u'), n2S: seg('n2S_u'), n2P: seg('n2P_u'), d_nt: v('d_nt'), z_C: v('z_C'), ouvert: !!document.querySelector('.flyout.on.picker') }; });
        verif(`assemblages · doubles cornières · ${fmt} : « Appliquer » recopie la solution conseillée — « Conforme », 89 %, le bloc « À corriger » a disparu, le « Prédimensionnement » est revenu sous les vérifications ; quatre rangées sur deux files (groupe S), des M16 et des L150x90x10 ; l'effort (200 kN), le grugeage et le niveau n'ont pas bougé`,
          !!a6.bloc && /^Conforme · 89\s?%$/.test(a6.bloc.etat) && a6.bloc.vert && !a6.corriger && a6.predim && !a6.gros && /M16/.test(a6.texte) && /L150x90x10/.test(a6.texte)
          && apres.V === '200' && apres.n1S === '4' && apres.n2S === '2' && apres.n2P === '1' && apres.d_nt === '50' && apres.z_C === '50' && !apres.ouvert, JSON.stringify({ bloc: a6.bloc, apres }));
        await onglet('resultat');
        await pg.screenshot({ path: path.join(OUT, `site_assemblages_solution_recopiee_${fmt}.png`) });
        await onglet('donnees');
        if (fmt === 'pc') {
          // la note PDF sans les taux (l'option de la rubrique « Options »), puis avec
          const noteA = async (nom) => {
            const [dl] = await Promise.all([pg.waitForEvent('download', { timeout: 180000 }), pg.click('.top [data-action="pdf"]')]);
            const fpdf = path.join(OUT, nom);
            await dl.saveAs(fpdf);
            return String(require('child_process').spawnSync('pdftotext', [fpdf, '-'], { encoding: 'utf8', maxBuffer: 1 << 26 }).stdout || '').replace(/\s+/g, ' ');
          };
          await rubriqueDe('#donnees input[data-chemin="note_taux"]');
          await pg.click('#donnees label.case:has(input[data-chemin="note_taux"])');
          await calmeA();
          const decochee = await pg.$eval('#donnees input[data-chemin="note_taux"]', (e) => !e.checked);
          const sansT = await noteA('site_assemblages_note_sans_taux.pdf');
          const reste = (sansT.replace(/au-(?:delà|dessus) de 100\s?%/g, '').match(/\d\s?%/g) || []).length;
          await pg.click('#donnees label.case:has(input[data-chemin="note_taux"])');
          await calmeA();
          const avecT = await noteA('site_assemblages_note_avec_taux.pdf');
          verif(`assemblages · doubles cornières · pc : la case décochée, la note PDF ne porte plus AUCUN pourcentage de résultat (« η max », les taux des tableaux et des formules) — le verdict « VÉRIFIÉ », les efforts et « OK » restent ; recochée, la note retrouve « η max 88,5 % »`,
            decochee && reste === 0 && !/η max/.test(sansT) && /VÉRIFIÉ/.test(sansT) && /\bOK\b/.test(sansT) && /200,0 kN/.test(sansT) && sansT.length > 2000
            && /η max 88,5\s?%/.test(avecT) && (avecT.match(/\d\s?%/g) || []).length >= 10, JSON.stringify({ decochee, reste, sans: sansT.length, avec: (avecT.match(/\d\s?%/g) || []).length }));
        }
        // ---- le plat d'âme à 30 kN (poutre–poutre et poutre–poteau) : la première solution tient la ductilité (un M20) et la
        //      hauteur recommandée (0,6·h : 175 mm sous un HEA 300 ; 240 mm — trois rangées — sous un IPE 400)
        for (const [typ, quoi, attendu] of [['plat_ame', 'poutre–poutre', '2 M20 · plat 175×90×8'], ['plat_ame_poteau', 'poutre–poteau', '3 M20 · plat 240×90×8']]) {
          await neuveA(`Plat d'âme 30 kN ${quoi} · ${fmt}`);
          await menuA('#donnees select[data-chemin="type"]', typ);
          await champA('#donnees input[data-chemin="v/V_Ed"]', '30');
          const s2 = await solutionsA();
          await pg.click('.flyout.on.picker#pk-solution .pk-row');
          await calmeA();
          const a7 = await lireA();
          verif(`assemblages · plat d'âme ${quoi} · ${fmt} : à V_Ed = 30 kN, la solution conseillée est « ${attendu} » (un M20 : 8 mm ≤ 0,42·d = 8,4 mm ; un plat de 0,6·h) — recopiée, « Conforme », sans l'avis de ductilité ni celui de la hauteur du plat`,
            s2.rows.length >= 3 && s2.rows[0].nom === attendu && s2.rows[0].etoile && s2.rows.every((x) => x.entier && x.dedans) && s2.boite
            && !!a7.bloc && /^Conforme · /.test(a7.bloc.etat) && !a7.msgs.some((x) => /Ductilité non assurée|hp < 0,6/.test(x)), JSON.stringify({ rows: s2.rows.map((x) => [x.nom, x.taux]), bloc: a7.bloc, msgs: a7.msgs }).slice(0, 600));
        }
        // ---- sans solution : la platine d'about à 400 kN — ce sont les PROFILÉS (le grugeage de la poutre portée)
        await neuveA(`Platine sans solution · ${fmt}`);
        await menuA('#donnees select[data-chemin="type"]', 'platine_about');
        await champA('#donnees input[data-chemin="v/V_Ed"]', '400');
        // (26/11/2026, le harnais SUIT : le résultat le dit lui-même, en tête du bloc « À corriger », et propose les profilés)
        const s3 = await lireA();
        const k3 = s3.corriger || { defauts: [], sols: [] };
        await onglet('resultat');
        await pg.screenshot({ path: path.join(OUT, `site_assemblages_aucune_solution_${fmt}.png`) });
        await onglet('donnees');
        verif(`assemblages · platine d'about · ${fmt} : à V_Ed = 400 kN, aucune disposition ne passe — le résultat s'ouvre sur « À corriger » qui le dit et dit quoi changer : « Aucune solution avec ces profilés. Au mieux, Poutre secondaire · grugeage – flexion + V reste à 224 % … Changer le profilé de la poutre secondaire …, ou réduire le grugeage. », puis « Profilés qui conviennent » ; aucun « Appliquer »`,
          !s3.gros && !!s3.corriger && k3.avant && !k3.sols.length && /^Aucune solution avec ces profilés\. Au mieux, Poutre secondaire · grugeage – flexion \+ V reste à 224\s?%/.test(k3.aucune)
          && /Changer le profilé de la poutre secondaire \(une âme plus épaisse, une poutre plus haute\), ou réduire le grugeage\.$/.test(k3.aucune) && k3.profils
          && !!s3.bloc && /^Non conforme · 227\s?%$/.test(s3.bloc.etat), JSON.stringify({ bloc: s3.bloc, corriger: s3.corriger }).slice(0, 700));
        // ---- la capture du propriétaire (26/11/2026) : HEA 320 sur HEA 400, 400 kN, M24, p1 = 65 — « les pinces, je suis pas bon : que
        //      ça me propose un truc qui serait correct »
        const doigtA = tel || fmt === 'tab1024';
        await menuA('#donnees select[data-chemin="v/prof_S"]', 'HEA 320');
        await menuA('#donnees select[data-chemin="v/boulon_u"]', 'M24');
        await champA('#donnees input[data-chemin="v/p1_u"]', '65');
        const c1 = await lireA();
        const kc = c1.corriger || { defauts: [], sols: [] };
        await onglet('resultat');
        await pg.screenshot({ path: path.join(OUT, `site_assemblages_a_corriger_${fmt}.png`) });
        await onglet('donnees');
        // (27/11/2026, le harnais SUIT le lot de clôture : la règle du groupe de boulons du SCI P358 Check 8 — n·Fb,min dès que
        //  Fb,min ≤ 0,8·Fv,Rd — fait peser la pince e1 de 25 mm sur TOUT le groupe : 97 → 151 % ; le grugeage, à 131 %, ne
        //  gouverne plus)
        verif(`assemblages · platine d'about · ${fmt} : la capture du propriétaire — plus de gros taux en tête (le bloc dit « Non conforme · 151 % » ; 131 % avant la règle du groupe de boulons du SCI) ; « À corriger · 2 défauts de géométrie » : la pince basse (« p1 65 → 60 mm », « hp 190 → 200 mm », « n1 3 → 2 ») et la platine trop étroite (« bp 150 → 155 mm », « p3 90 → 85 mm ») — chaque bouton dans la colonne${doigtA ? ', 44 px au doigt' : ''} ; les deux alertes ne sont pas redites dans les messages ; la ligne « Géométrie » dit ce qu'elle compare`,
          !c1.gros && !!c1.bloc && /^Non conforme · 151\s?%$/.test(c1.bloc.etat) && !!c1.corriger && kc.avant && kc.etat === '2 défauts de géométrie'
          && JSON.stringify(kc.defauts.map((d) => d.titre)) === '["Impossible — pince basse du groupe de boulons","Impossible — platine trop étroite (pince e2)"]'
          && JSON.stringify(kc.defauts.map((d) => d.rets.map((r) => r.t))) === '[["p1 65 → 60 mm","hp 190 → 200 mm","n1 3 → 2"],["bp 150 → 155 mm","p3 90 → 85 mm"]]'
          && kc.defauts.every((d) => d.rets.every((r) => r.dedans && (!doigtA || r.h >= 44))) && !c1.msgs.some((x) => /platine trop étroite|pince basse/.test(x))
          && /Géométrie.*Platine – e1 \(haut\/bas, valeur mini\) : 25,0 mm < 31,2 mm/.test(c1.texte) && /^Aucune solution avec ces profilés\. Au mieux/.test(kc.aucune) && kc.profils,
          JSON.stringify({ bloc: c1.bloc, corriger: c1.corriger, msgs: c1.msgs }).slice(0, 1100));
        await onglet('resultat');
        await pg.click('#resultat .asm-ret[data-chemin="v/bp_u"]');
        await calmeA();
        const c2 = await lireA();
        const bp2 = await pg.$eval('#donnees input[data-chemin="v/bp_u"]', (e) => e.value);
        verif(`assemblages · platine d'about · ${fmt} : un appui sur « bp 150 → 155 mm » : le champ bp des Données vaut 155, la platine n'est plus « trop étroite » — il reste UN défaut (la pince basse)`,
          bp2 === '155' && !!c2.corriger && c2.corriger.etat === '1 défaut de géométrie' && c2.corriger.defauts.length === 1 && c2.corriger.defauts[0].titre === 'Impossible — pince basse du groupe de boulons',
          JSON.stringify({ bp2, corriger: c2.corriger }).slice(0, 500));
        // « Profilés qui conviennent » : cherchés au clic, chacun avec SA solution vérifiée
        // (27/11/2026, le harnais SUIT le lot de clôture : Av = 0,9·hp·tw (SCI P358 Check 4) — le HEA 340 passe de 98 à 102 %
        //  sur le cisaillement de l'âme, et plus AUCUN HEA ne convient à 400 kN ; la fenêtre le dit et conseille une autre
        //  famille : on ajoute la puce « HEB », le HEB 320 convient)
        await onglet('resultat');
        await pg.click('#resultat .asm-corr [data-pk="profil_solution"]');
        await pg.waitForSelector('.flyout.on.picker#pk-profil_solution', { timeout: 120000 });
        await pg.waitForTimeout(350);
        const lirePf = () => pg.evaluate((VIS) => {
          const net = (t) => String(t || '').replace(/\s+/g, ' ').trim();
          const f = document.querySelector('.flyout.on.picker#pk-profil_solution'), fr = f.getBoundingClientRect(), a = f.querySelector('.asm-aucune');
          return { titre: net((f.querySelector('.fl-h b') || {}).textContent), tete: a && a.checkVisibility(VIS) ? net(a.textContent) : '',
            rows: [...f.querySelectorAll('.pk-row')].map((r) => { const q = r.getBoundingClientRect(), c = r.querySelector('.chip');
              return { nom: net(r.querySelector('.nm').textContent), taux: net(c.textContent), niveau: [...c.classList].filter((k) => k.length === 1).join(''), etoile: r.classList.contains('opt'),
                detail: r.dataset.prop || '', h: Math.round(q.height), dedans: r.checkVisibility(VIS) && q.left >= fr.left - 0.5 && q.right <= fr.right + 0.5 && q.bottom <= fr.bottom + 0.5 }; }),
            familles: [...f.querySelectorAll('.fchip')].map((x) => `${net(x.textContent)}${x.classList.contains('on') ? '*' : ''}`).join(' '),
            boite: fr.left >= -0.5 && fr.right <= innerWidth + 0.5 && fr.top >= -0.5 && fr.bottom <= innerHeight + 0.5 && fr.width >= 280 };
        }, VIS_A);
        const pf0 = await lirePf();
        verif(`assemblages · platine d'about · ${fmt} : « Profilés qui conviennent · poutre secondaire », famille HEA — AUCUN ne convient à 400 kN : la fenêtre le dit, avec la raison du premier (« HEA 340 : Poutre secondaire · âme – cisaillement sur hp reste à 102 %. ») et le conseil (« Essayer une autre famille… ») ; aucune ligne ; les puces des familles ; la fenêtre dans l'écran`,
          pf0.titre === 'Profilés qui conviennent · poutre secondaire' && pf0.rows.length === 0
          && /^Aucun des profilés essayés ne convient \(HEA 340, HEA 360, HEA 400, HEA 450…\) — HEA 340 : Poutre secondaire · âme – cisaillement sur hp reste à 102\s?%\. Essayer une autre famille, réduire le grugeage ou revoir les efforts\.$/.test(pf0.tete)
          && pf0.familles === 'IPE HEA* HEB HEM' && pf0.boite, JSON.stringify(pf0).slice(0, 800));
        await pg.click('.flyout.on.picker#pk-profil_solution .fchip[data-famille="HEB"]');
        await pg.waitForSelector('.flyout.on.picker#pk-profil_solution .pk-row', { timeout: 120000 });
        await pg.waitForTimeout(350);
        const pf = await lirePf();
        await pg.screenshot({ path: path.join(OUT, `site_assemblages_profils_${fmt}.png`) });
        verif(`assemblages · platine d'about · ${fmt} : la puce « HEB » ajoutée, SEUL ce qui convient est listé : « HEB 320 » (88 %, ★ le plus petit) et « HEB 340 » (89 %), chacun avec sa solution ; les six profilés essayés sans solution sont comptés, avec la raison du premier (« HEB 280 : Poutre secondaire · grugeage – flexion + V reste à 149 %. ») ; les puces HEA et HEB allumées ; la fenêtre dans l'écran`,
          pf.titre === 'Profilés qui conviennent · poutre secondaire' && pf.rows.length === 2 && pf.rows[0].nom === 'HEB 320' && /^88\s?%$/.test(pf.rows[0].taux) && pf.rows[0].etoile
          && pf.rows[1].nom === 'HEB 340' && /^89\s?%$/.test(pf.rows[1].taux) && !pf.rows[1].etoile
          && pf.rows.every((r) => r.dedans && /solution : <b>[^<]*M\d\d · platine/.test(r.detail) && (!doigtA || r.h >= 40))
          && /^6 profilés essayés sans solution \(HEB 280, HEB 300, HEA 340, HEA 360…\) — HEB 280 : Poutre secondaire · grugeage – flexion \+ V reste à 149\s?%\.$/.test(pf.tete)
          && pf.familles === 'IPE HEA* HEB* HEM' && pf.boite, JSON.stringify(pf).slice(0, 800));
        await pg.click('.flyout.on.picker#pk-profil_solution .pk-row');
        await calmeA();
        const c3 = await lireA();
        const ap3 = await pg.evaluate(() => { const v = (k) => { const e = document.querySelector(`#donnees [data-chemin="v/${k}"]`); return e ? e.value : null; };
          return { prof_S: v('prof_S'), prof_P: v('prof_P'), V: v('V_Ed'), d_nt: v('d_nt'), l_n: v('l_n'), z_C: v('z_C'), ouvert: !!document.querySelector('.flyout.on.picker') }; });
        verif(`assemblages · platine d'about · ${fmt} : « HEB 320 » retenu : le profilé ET sa solution sont recopiés — « Conforme · 88 % », plus de bloc « À corriger » ; la poutre principale (HEA 400), l'effort (400 kN), le grugeage et le niveau n'ont pas bougé`,
          !!c3.bloc && /^Conforme · 88\s?%$/.test(c3.bloc.etat) && !c3.corriger && c3.predim && ap3.prof_S === 'HEB 320' && ap3.prof_P === 'HEA 400' && ap3.V === '400'
          && ap3.d_nt === '50' && ap3.l_n === '150' && ap3.z_C === '50' && !ap3.ouvert, JSON.stringify({ bloc: c3.bloc, ap3 }));
        // ---- (26/11/2026) le DESSIN SE MANIPULE — « avant, je cliquais sur le dessin et je pouvais tout choisir […] réactive ça »
        //      Un vrai toucher à la tablette et au téléphone, un clic à la souris au PC ; on lit ce que l'œil voit.
        const pointA = (sel) => pg.evaluate((sel) => {
          const el = document.querySelector(`#stage .view.on ${sel}`);
          if (!el) return null;
          for (const f of [...el.querySelectorAll('path, rect, polygon, circle, text')]) {
            const r = f.getBoundingClientRect();
            if (r.width < 1 || r.height < 1) continue;
            for (const fy of [0.5, 0.25, 0.75, 0.1, 0.9]) for (const fx of [0.5, 0.25, 0.75, 0.1, 0.9]) {
              const x = r.left + r.width * fx, y = r.top + r.height * fy, e = document.elementFromPoint(x, y);
              if (e && el.contains(e)) return { x, y };
            }
          }
          return null;
        }, sel);
        const toucherA = async (x, y) => { if (doigtA) await pg.touchscreen.tap(x, y); else await pg.mouse.click(x, y); await pg.waitForTimeout(350); };
        const appuyerA = async (sel) => { const q = await pointA(sel); if (!q) throw new Error(`rien à toucher : ${sel}`); await toucherA(q.x, q.y); };
        const dessinA = () => pg.evaluate((VIS) => {
          const vu = (e) => !!e && e.checkVisibility(VIS) && e.getBoundingClientRect().width > 0;
          const dans = (e) => { const r = e.getBoundingClientRect(); return r.left >= -0.5 && r.right <= innerWidth + 0.5 && r.top >= -0.5 && r.bottom <= innerHeight + 0.5; };
          const sa = document.querySelector('.sf-saisie'), fl = [...document.querySelectorAll('.flyout.on')].filter(vu), bench = document.querySelector('.bench');
          const svg = document.querySelector('#stage .view.on .draw > svg');
          return { saisie: vu(sa) ? { v: sa.value, h: Math.round(sa.getBoundingClientRect().height), corps: parseFloat(getComputedStyle(sa).fontSize), dedans: dans(sa), actif: document.activeElement === sa } : null,
            volets: fl.map((x) => x.id).join(), voletDedans: fl.every(dans),
            rubriques: [...document.querySelectorAll('#donnees .sec.open')].filter(vu).map((x) => x.dataset.sec).join(),
            vise: [...document.querySelectorAll('#donnees .et-vise')].filter(vu).length, onglet: bench.dataset.tab || '', plein: bench.classList.contains('plein'),
            zoom: svg && svg.zoomPose ? Math.round(svg.zoomPose.z * 100) : 100, pose: svg ? svg.style.transform : '' };
        }, VIS_A);
        const valA = (k) => pg.$eval(`#donnees [data-chemin="v/${k}"]`, (e) => e.value);
        await neuveA(`Dessin qui se manipule · ${fmt}`);
        await menuA('#donnees select[data-chemin="type"]', 'plat_ame');
        await onglet('dessin');
        const cib = await pg.evaluate((VIS) => {
          const q = (x) => [...document.querySelectorAll(`#stage .view.on ${x}`)].filter((e) => e.checkVisibility(VIS));
          const gras = q('[data-plan-cote] text').every((t) => +getComputedStyle(t).fontWeight >= 600);
          return { cotes: q('[data-plan-cote]').length, pk: q('[data-plan-pk]').map((e) => e.dataset.planPk).sort().join(), champs: q('[data-plan-champ]').map((e) => e.dataset.planChamp).sort().join(),
            clics: q('[data-plan-clic]').length, glisser: q('[data-drag], [data-drag2]').length, gras,
            sansCible: q('g.ed, g[tabindex]').filter((e) => !['planCote', 'planPk', 'planChamp', 'planClic'].some((k) => k in e.dataset)).length };
        }, VIS_A);
        verif(`assemblages · dessin · ${fmt} : l'élévation du plat d'âme porte ses cibles — au moins dix cotes cliquables (en gras), les deux poutres et les boulons (leurs sélecteurs), le plat, les efforts et le groupe (leurs champs), « + » et « − » ; rien ne promet un geste sans cible, aucun reste du glisser`,
          cib.cotes >= 10 && cib.gras && cib.pk === 'boulon,prof_P,prof_S' && cib.champs === 'v/V_Ed,v/n1_u,v/tp_u' && cib.clics === 2 && cib.glisser === 0 && cib.sansCible === 0, JSON.stringify(cib));
        // une COTE : un appui ouvre un champ SUR elle ; la valeur tapée part au moteur
        await appuyerA('[data-key="p1_u"]');
        const d1 = await dessinA();
        await pg.screenshot({ path: path.join(OUT, `site_assemblages_dessin_cote_${fmt}.png`) });
        // (27/11/2026, le harnais SUIT le lot de clôture : le plat par défaut tient e1 = 2d = 40 mm (arbitrage A3) — p1 60 → 55,
        //  la même hauteur de plat)
        verif(`assemblages · dessin · ${fmt} : un appui sur la cote « p1 55 » ouvre un champ posé sur elle — sa valeur (55), le curseur dedans, dans l'écran${doigtA ? ' ; au doigt, 44 px de haut et 16 px de corps (iOS n\'agrandit pas la page)' : ''} ; aucune fenêtre ne s'ouvre`,
          !!d1.saisie && d1.saisie.v === '55' && d1.saisie.dedans && d1.saisie.actif && (!doigtA || (d1.saisie.h >= 44 && d1.saisie.corps >= 16)) && !d1.volets, JSON.stringify(d1));
        await pg.fill('.sf-saisie', '65');
        await pg.keyboard.press('Enter');
        await calmeA();
        const d2 = await pg.evaluate(() => ({ champ: (document.querySelector('#donnees [data-chemin="v/p1_u"]') || {}).value, saisie: !!document.querySelector('.sf-saisie'),
          dessin: [...document.querySelectorAll('#stage .view.on [data-key="p1_u"] text')].map((t) => t.textContent.replace(/\s+/g, ' ').trim()) }));
        verif(`assemblages · dessin · ${fmt} : « 65 » tapé sur la cote, Entrée — le champ p1 des Données vaut 65, le dessin refait écrit « p1 65 », le champ posé sur la cote s'est refermé`,
          d2.champ === '65' && d2.dessin.length >= 1 && d2.dessin.every((t) => /\b65$/.test(t)) && !d2.saisie, JSON.stringify(d2));
        // les PIÈCES : la poutre → le sélecteur de son profilé ; un boulon → celui des boulons, et la ligne choisie est retenue
        await appuyerA('[data-group="beamS"]');
        await pg.waitForSelector('.flyout.on.picker#pk-prof_S', { timeout: 60000 }).catch(() => {});
        await pg.waitForTimeout(300);
        const d3 = await dessinA();
        await pg.screenshot({ path: path.join(OUT, `site_assemblages_dessin_profil_${fmt}.png`) });
        await fermerA();
        await appuyerA('[data-group="bolts"]');
        await pg.waitForSelector('.flyout.on.picker#pk-boulon', { timeout: 60000 }).catch(() => {});
        await pg.waitForTimeout(300);
        const d4 = await dessinA();
        await pg.click('.flyout.on.picker#pk-boulon .pk-row[data-choix="M16"]');
        await calmeA();
        const boulonA = await valA('boulon_u');
        verif(`assemblages · dessin · ${fmt} : un appui sur la poutre secondaire ouvre le sélecteur de son profilé, un appui sur un boulon celui des boulons — chacun dans l'écran ; « M16 » choisi dans la liste est retenu`,
          d3.volets === 'pk-prof_S' && d3.voletDedans && d4.volets === 'pk-boulon' && d4.voletDedans && boulonA === 'M16' && !d3.saisie && !d4.saisie, JSON.stringify({ d3, d4, boulonA }));
        // « + » : une rangée de plus ; le plat : son champ des Données
        await onglet('dessin');
        const n0A = await valA('n1_u');
        await appuyerA('[data-action="n1_u:+1"]');
        await calmeA();
        const n1A = await valA('n1_u');
        await onglet('dessin');
        await appuyerA('[data-group="plate"]');
        await pg.waitForTimeout(450);
        const d5 = await dessinA();
        verif(`assemblages · dessin · ${fmt} : « + » du groupe de boulons ajoute une rangée (${n0A} → ${+n0A + 1}) ; un appui sur le plat mène à son champ — la rubrique « Plat d'âme » s'ouvre (elle seule), sa ligne s'éclaire${tel ? ' ; au téléphone, l\'onglet Données vient devant' : ''}`,
          +n1A === +n0A + 1 && d5.rubriques === 'pl' && d5.vise === 1 && (!tel || d5.onglet === 'donnees') && !d5.volets && !d5.saisie, JSON.stringify({ n0A, n1A, d5 }));
        // un GLISSER n'ouvre rien (le dessin agrandi se déplace) ; au doigt, une cote proche du doigt l'emporte sur la pièce
        await onglet('dessin');
        await pg.click('#zoom [data-zoom="plus"]');
        await pg.click('#zoom [data-zoom="plus"]');
        await pg.waitForTimeout(250);
        const g0 = await dessinA();
        const qS = await pointA('[data-group="beamP"]');
        if (doigtA) {
          const cdp = await cx.newCDPSession(pg);
          await cdp.send('Input.dispatchTouchEvent', { type: 'touchStart', touchPoints: [{ x: qS.x, y: qS.y }] });
          for (let i = 1; i <= 6; i++) await cdp.send('Input.dispatchTouchEvent', { type: 'touchMove', touchPoints: [{ x: qS.x - 8 * i, y: qS.y - 6 * i }] });
          await cdp.send('Input.dispatchTouchEvent', { type: 'touchEnd', touchPoints: [] });
          await cdp.detach();
        } else {
          await pg.mouse.move(qS.x, qS.y); await pg.mouse.down(); await pg.mouse.move(qS.x - 24, qS.y - 18, { steps: 4 }); await pg.mouse.move(qS.x - 48, qS.y - 36, { steps: 4 }); await pg.mouse.up();
        }
        await pg.waitForTimeout(500);
        const g1 = await dessinA();
        verif(`assemblages · dessin · ${fmt} : agrandi (${g0.zoom} %), un GLISSER qui part d'une poutre déplace le dessin et n'ouvre RIEN — ni sélecteur, ni champ ; le zoom est gardé`,
          g0.zoom > 140 && g1.zoom === g0.zoom && g1.pose !== g0.pose && !g1.volets && !g1.saisie, JSON.stringify({ g0, g1 }));
        if (doigtA) {
          const pres = await pg.evaluate(() => {
            const cs = [...document.querySelectorAll('#stage .view.on [data-plan-cote], #stage .view.on [data-plan-clic]')];
            const dist = (r, x, y) => Math.hypot(Math.max(r.left - x, 0, x - r.right), Math.max(r.top - y, 0, y - r.bottom));
            const draw = document.querySelector('#stage .view.on .draw').getBoundingClientRect();
            for (const c of cs.filter((e) => e.hasAttribute('data-plan-cote'))) {
              const r = c.getBoundingClientRect();
              for (const [x, y] of [[r.right + 9, r.top + r.height / 2], [r.left - 9, r.top + r.height / 2], [r.left + r.width / 2, r.bottom + 9], [r.left + r.width / 2, r.top - 9]]) {
                if (x < draw.left + 2 || x > draw.right - 2 || y < draw.top + 2 || y > draw.bottom - 2) continue;
                const e = document.elementFromPoint(x, y);
                if (!e || !e.closest('.view.on .draw') || c.contains(e) || e.closest('[data-plan-cote], [data-plan-clic]')) continue;
                if (cs.every((o) => o === c || dist(o.getBoundingClientRect(), x, y) > 18)) return { x, y, cle: c.dataset.key, sur: e.closest('[data-plan-pk], [data-plan-champ]') ? 'une pièce' : 'le vide' };
              }
            }
            return null;
          });
          if (pres) await toucherA(pres.x, pres.y);
          const d6 = await dessinA();
          const attendue = pres ? String(await valA(pres.cle)) : '';
          verif(`assemblages · dessin · ${fmt} : au doigt, un appui à 9 px d'une cote (sur ${pres ? pres.sur : '?'}) ouvre CETTE cote — la petite cible l'emporte sur la pièce touchée (un dessin dense se touche)`,
            !!pres && !!d6.saisie && d6.saisie.v === attendue && !d6.volets, JSON.stringify({ pres, d6, attendue }));
          await pg.keyboard.press('Escape');
          await pg.waitForTimeout(200);
        } else {
          // à la SOURIS : un double clic sur une pièce du dessin agrandi garde le zoom (le geste pris n'est pas aussi celui de la
          // toile) ; au clavier, Entrée sur une cote l'ouvre ; en plein écran, une pièce le quitte pour montrer son sélecteur
          const qP = await pointA('[data-group="beamP"]');
          await pg.mouse.dblclick(qP.x, qP.y);
          await pg.waitForSelector('.flyout.on.picker#pk-prof_P', { timeout: 60000 }).catch(() => {});
          await pg.waitForTimeout(400);
          const d7 = await dessinA();
          await fermerA();
          await pg.focus('#stage .view.on [data-key="e1_u"]');
          await pg.keyboard.press('Enter');
          await pg.waitForTimeout(250);
          const d8 = await dessinA();
          const e1A = await valA('e1_u');
          await pg.keyboard.press('Escape');
          await pg.waitForTimeout(200);
          const d8b = await dessinA();
          await pg.click('#zoom [data-plein]');
          await pg.waitForTimeout(300);
          const pleinAvant = (await dessinA()).plein;
          await appuyerA('[data-group="bolts"]');
          await pg.waitForSelector('.flyout.on.picker#pk-boulon', { timeout: 60000 }).catch(() => {});
          await pg.waitForTimeout(300);
          const d9 = await dessinA();
          await fermerA();
          verif(`assemblages · dessin · pc : un DOUBLE clic sur une poutre du dessin agrandi ouvre son sélecteur et garde le zoom (${g0.zoom} %) ; au clavier, Entrée sur la cote « e1 » ouvre son champ (sa valeur), Échap le referme sans rien changer ; en plein écran, un appui sur un boulon quitte le plein écran et montre le sélecteur`,
            d7.volets === 'pk-prof_P' && d7.zoom === g0.zoom && !!d8.saisie && d8.saisie.v === String(e1A) && d8.saisie.actif && !d8b.saisie && (await valA('e1_u')) === e1A
            && pleinAvant && !d9.plein && d9.volets === 'pk-boulon' && d9.voletDedans, JSON.stringify({ d7, d8, pleinAvant, d9 }));
        }
        // ---- (03/12/2026) le JOINT PAR ÉCLISSES — la huitième configuration : la continuité de deux poutres en I (N, V, M).
        //      Ce que l'œil voit, aux trois formats : le menu, les quatre vues, les sept rubriques, les cartes de combinaison ;
        //      le résultat (une ligne par pièce, une par combinaison, la résistance du joint) ; le dessin, entier dans la toile,
        //      avec ses cibles ; la vue « Efforts » suit la combinaison choisie ; une cote se tape, « + » ajoute une rangée, une
        //      pièce mène à son champ ; M = 120 kN·m : « À corriger », la solution qui garde les M20 s'applique d'un appui ; une
        //      pince de 20 mm : sa retouche ; au PC, la note PDF (calcul · efforts dans les boulons et formules · plan).
        const netJ = (t) => String(t || '').replace(/\s+/g, ' ').trim();
        await neuveA(`Joint par éclisses · ${fmt}`);
        await menuA('#donnees select[data-chemin="type"]', 'eclisses');
        const j0 = await pg.evaluate(() => {
          const net = (t) => String(t || '').replace(/\s+/g, ' ').trim(), ef = document.querySelector('#donnees .sec[data-sec="ef"]');
          return { menu: net((document.querySelector('#donnees select[data-chemin="type"] option:checked') || {}).textContent),
            vues: [...document.querySelectorAll('#vues button')].map((x) => net(x.textContent)),
            rubriques: [...document.querySelectorAll('#donnees .sec[data-sec]')].map((x) => `${x.dataset.sec}:${net((x.querySelector('.tt') || {}).textContent)}`),
            cartes: ef ? ef.querySelectorAll('.secard.asm-combi').length : 0, ajouter: !!(ef && ef.querySelector('[data-chemin="v/combis/+"]')),
            choix: !!(ef && ef.querySelector('select[data-chemin="cas_vu"]')) };
        });
        const j1 = await lireA();
        verif(`assemblages · éclisses · ${fmt} : le menu Configuration dit « Poutre – Poutre · Éclisses » ; la toile porte quatre vues — « Élévation », « Plan », « Coupe », « Efforts » ; sept rubriques — Assemblage · Poutres · Couvre-joints de semelle · Éclisses d'âme · Boulons · Efforts ELU · Options ; deux combinaisons, « Ajouter une combinaison » et le choix des efforts dessinés`,
          j0.menu === 'Poutre – Poutre · Éclisses' && JSON.stringify(j0.vues) === '["Élévation","Plan","Coupe","Efforts"]'
          && JSON.stringify(j0.rubriques) === JSON.stringify(['as:Assemblage', 'pt:Poutres', 'cj:Couvre-joints de semelle', "ea:Éclisses d'âme", 'bo:Boulons', 'ef:Efforts ELU', 'op:Options'])
          && j0.cartes === 2 && j0.ajouter && j0.choix, JSON.stringify(j0));
        const lignesJ = ['Boulons de semelle', 'Couvre-joints', 'Semelles', "Boulons d'âme", "Éclisses d'âme", 'Âme', 'ELU 1 · gravitaire', 'ELU 2 · soulèvement', 'Résistance du joint', 'Géométrie'];
        // (l'en-tête : le statut « Conforme » au PC et à la tablette, la pastille du taux — « 50 % », verte — au téléphone)
        verif(`assemblages · éclisses · ${fmt} : la note neuve (le joint de la note du bureau : HEA 280, 28 M20) est « Conforme », en vert — « Conforme · 50 % », sans gros taux en tête ; le résultat porte une ligne par pièce, une par combinaison, la résistance du joint (partielle, 96,7 kN·m) et la géométrie ; le « Prédimensionnement » suit ; l'avis des boulons non précontraints est visible`,
          !j1.gros && !!j1.entete && j1.entete.niveau === 'p' && (tel ? /^50\s?%$/ : /^Conforme$/).test(j1.entete.texte) && !!j1.bloc && /^Conforme · 50\s?%$/.test(j1.bloc.etat) && j1.bloc.vert && !j1.corriger && j1.predim
          && lignesJ.every((x) => j1.texte.includes(x)) && /96,7\s?kN·m/.test(j1.texte) && /partielle/.test(j1.texte)
          && j1.msgs.some((x) => x.startsWith('Boulons non précontraints : le joint peut glisser (avis)')), court(j1) + ' | ' + lignesJ.filter((x) => !j1.texte.includes(x)).join());
        // le dessin : ce que l'œil voit (sa boîte dans la toile), et ses cibles
        const vueJ = () => pg.evaluate((VIS) => {
          const net = (t) => String(t || '').replace(/\s+/g, ' ').trim();
          const q = (x) => [...document.querySelectorAll(`#stage .view.on ${x}`)].filter((e) => e.checkVisibility(VIS));
          const uniq = (a) => [...new Set(a)].sort().join();
          const svg = document.querySelector('#stage .view.on .draw > svg'), st = document.getElementById('stage').getBoundingClientRect(), r = svg ? svg.getBoundingClientRect() : null;
          return { cotes: q('[data-plan-cote]').length, gras: q('[data-plan-cote] text').every((t) => +getComputedStyle(t).fontWeight >= 600),
            pk: uniq(q('[data-plan-pk]').map((e) => e.dataset.planPk)), champs: uniq(q('[data-plan-champ]').map((e) => e.dataset.planChamp)), clics: q('[data-plan-clic]').length,
            sansCible: q('g.ed, g[tabindex]').filter((e) => !['planCote', 'planPk', 'planChamp', 'planClic'].some((k) => k in e.dataset)).length,
            texte: svg ? net(q('.draw > svg text').map((t) => t.textContent).join(' | ')) : '', boite: r ? [Math.round(r.width), Math.round(r.height)] : null,
            dedans: !!r && svg.checkVisibility(VIS) && r.width > 150 && r.height > 80 && r.left >= st.left - 1 && r.right <= st.right + 1 && r.top >= st.top - 1 && r.bottom <= st.bottom + 1 };
        }, VIS_A);
        await onglet('dessin');
        const jd = await vueJ();
        await pg.screenshot({ path: path.join(OUT, `site_assemblages_eclisses_${fmt}.png`) });
        verif(`assemblages · éclisses · ${fmt} : l'élévation est dessinée, entière dans la toile, et porte ses cibles — dix cotes cliquables (en gras), la poutre et les boulons (leurs sélecteurs), le couvre-joint, l'éclisse et les deux groupes de boulons (leurs champs), « + » et « − » de chaque groupe ; rien ne promet un geste sans cible`,
          jd.dedans && jd.cotes === 10 && jd.gras && jd.pk === 'boulon,prof_P' && jd.champs === 'v/nr_s,v/nr_w,v/tp_w,v/tpe_s' && jd.clics === 4 && jd.sansCible === 0, JSON.stringify({ ...jd, texte: undefined }));
        // la vue « Efforts » : la combinaison la plus chargée, puis celle que l'on choisit (« Efforts dessinés », rubrique Efforts ELU)
        await pg.click('#vues [data-vue="efforts"]');
        await pg.waitForTimeout(400);
        const jf = await vueJ();
        await pg.screenshot({ path: path.join(OUT, `site_assemblages_eclisses_efforts_${fmt}.png`) });
        await menuA('#donnees select[data-chemin="cas_vu"]', '1');
        await onglet('dessin');
        const jg = await vueJ();
        verif(`assemblages · éclisses · ${fmt} : la vue « Efforts » dessine la combinaison la plus chargée — « ELU 1 · gravitaire · M = 22,88 kN·m · V = 88,0 kN · N = 0,0 kN », chaque semelle (compression et traction de 89,0 kN, 22,3 kN par boulon), le boulon d'âme le plus chargé (35,2 kN) ; entière dans la toile, sans cible (un résultat, pas une saisie)`,
          jf.dedans && /ELU 1 · gravitaire · M = 22,88 kN·m · V = 88,0 kN · N = 0,0 kN/.test(jf.texte) && /compression 89,0 kN · 22,3 kN par boulon/.test(jf.texte)
          && /traction 89,0 kN · 22,3 kN par boulon/.test(jf.texte) && /35,2 kN/.test(jf.texte) && jf.cotes + jf.clics === 0 && !jf.pk && !jf.champs, JSON.stringify(jf).slice(0, 700));
        verif(`assemblages · éclisses · ${fmt} : « Efforts dessinés » sur « ELU 2 · soulèvement » : la vue reste « Efforts » et suit — « M = -12,00 kN·m · V = -35,0 kN », les semelles à 46,7 kN (11,7 kN par boulon), le boulon d'âme le plus chargé à 14,6 kN`,
          jg.dedans && /ELU 2 · soulèvement · M = -12,00 kN·m · V = -35,0 kN · N = 0,0 kN/.test(jg.texte) && /traction 46,7 kN · 11,7 kN par boulon/.test(jg.texte)
          && /compression 46,7 kN · 11,7 kN par boulon/.test(jg.texte) && /14,6 kN/.test(jg.texte) && !/ELU 1 · gravitaire/.test(jg.texte), JSON.stringify(jg).slice(0, 700));
        // le dessin se manipule : une cote se tape, « + » ajoute une rangée de semelle, le couvre-joint mène à son champ
        await pg.click('#vues [data-vue="elevation"]');
        await pg.waitForTimeout(400);
        await appuyerA('[data-key="p1_s"]');
        const jh = await dessinA();
        await pg.fill('.sf-saisie', '70');
        await pg.keyboard.press('Enter');
        await calmeA();
        const ji = await pg.evaluate(() => ({ champ: (document.querySelector('#donnees [data-chemin="v/p1_s"]') || {}).value, saisie: !!document.querySelector('.sf-saisie'),
          dessin: [...document.querySelectorAll('#stage .view.on [data-key="p1_s"] text')].map((t) => t.textContent.replace(/\s+/g, ' ').trim()) }));
        verif(`assemblages · éclisses · ${fmt} : un appui sur la cote « p1 60 » des boulons de semelle ouvre un champ posé sur elle (60, le curseur dedans, dans l'écran${doigtA ? ' ; au doigt, 44 px de haut et 16 px de corps' : ''}) ; « 70 » tapé, Entrée — le champ p1 des Données vaut 70 et le dessin refait écrit « p1 70 »`,
          !!jh.saisie && jh.saisie.v === '60' && jh.saisie.dedans && jh.saisie.actif && (!doigtA || (jh.saisie.h >= 44 && jh.saisie.corps >= 16)) && !jh.volets
          && ji.champ === '70' && ji.dessin.length >= 1 && ji.dessin.every((t) => /\b70$/.test(t)) && !ji.saisie, JSON.stringify({ jh, ji }));
        await onglet('dessin');
        const nJ0 = await valA('nr_s');
        await appuyerA('[data-action="nr_s:+1"]');
        await calmeA();
        const nJ1 = await valA('nr_s');
        await onglet('dessin');
        await appuyerA('[data-group="cje_s"]');
        await pg.waitForTimeout(450);
        const jk = await dessinA();
        const jl = await lireA();
        verif(`assemblages · éclisses · ${fmt} : « + » du groupe de boulons de semelle ajoute une rangée (${nJ0} → ${+nJ0 + 1}) ; un appui sur le couvre-joint mène à son champ — la rubrique « Couvre-joints de semelle » s'ouvre (elle seule), sa ligne s'éclaire${tel ? ' ; au téléphone, l\'onglet Données vient devant' : ''} ; le joint reste « Conforme »`,
          +nJ0 === 2 && +nJ1 === 3 && jk.rubriques === 'cj' && jk.vise === 1 && (!tel || jk.onglet === 'donnees') && !jk.volets && !jk.saisie && !!jl.bloc && /^Conforme · 50\s?%$/.test(jl.bloc.etat),
          JSON.stringify({ nJ0, nJ1, jk, bloc: jl.bloc }));
        // les combinaisons : une carte de plus (« ELU 3 »), ses champs lisibles dans la colonne ; retirée, il en reste deux
        await boutonA('#donnees [data-chemin="v/combis/+"]');
        const cartesJ = () => pg.evaluate((VIS) => {
          const ef = document.querySelector('#donnees .sec[data-sec="ef"]'), box = document.getElementById('donnees').getBoundingClientRect();
          const ins = [...ef.querySelectorAll('.secard.asm-combi input')];
          return { cartes: ef.querySelectorAll('.secard.asm-combi').length, noms: ins.filter((e) => /\/nom$/.test(e.dataset.chemin)).map((e) => e.value), champs: ins.length,
            lisibles: ins.every((e) => { const r = e.getBoundingClientRect(); return e.checkVisibility(VIS) && r.width >= 36 && r.left >= box.left - 0.5 && r.right <= box.right + 0.5; }),
            h: Math.min(...ins.map((e) => Math.round(e.closest('.field').getBoundingClientRect().height))), retirer: ef.querySelectorAll('.secard.asm-combi button.moins').length,
            // la hauteur d'un champ ORDINAIRE de la même rubrique (le menu « Efforts dessinés ») : celle de l'établi à ce format
            ordinaire: Math.round(((ef.querySelector('select[data-chemin="cas_vu"]') || ef).closest('.field') || ef).getBoundingClientRect().height) };
        }, VIS_A);
        const jm = await cartesJ();
        await pg.$eval('#donnees .sec[data-sec="ef"]', (s) => s.scrollIntoView({ block: 'start' }));
        await pg.waitForTimeout(200);
        await pg.screenshot({ path: path.join(OUT, `site_assemblages_eclisses_combinaisons_${fmt}.png`) });
        await boutonA('#donnees [data-chemin="v/combis/2/-"]');
        const jn = await cartesJ();
        // (03/12/2026, le harnais SUIT : à la tablette les champs de l'établi font 30 px — la mise en page du PC —, ceux des cartes
        //  comme les autres ; 40 px au moins au téléphone. La première écriture demandait 40 px « au doigt », tablette comprise)
        verif(`assemblages · éclisses · ${fmt} : « Ajouter une combinaison » pose une troisième carte, « ELU 3 » — nom, N, V, M et « retirer », chaque champ lisible dans la colonne, aussi haut qu'un champ ordinaire de la rubrique${tel ? ' (40 px au moins au téléphone)' : ''} ; retirée, il reste les deux premières`,
          jm.cartes === 3 && JSON.stringify(jm.noms) === '["ELU 1 · gravitaire","ELU 2 · soulèvement","ELU 3"]' && jm.champs === 12 && jm.lisibles && jm.retirer === 3 && jm.h >= jm.ordinaire - 1 && jm.ordinaire >= 28 && (!tel || jm.h >= 40)
          && jn.cartes === 2 && JSON.stringify(jn.noms) === '["ELU 1 · gravitaire","ELU 2 · soulèvement"]', JSON.stringify({ jm, jn }));
        // ---- M = 120 kN·m sur un joint neuf : « À corriger », la solution qui garde les M20, puis la conseillée
        await neuveA(`Joint par éclisses à corriger · ${fmt}`);
        await menuA('#donnees select[data-chemin="type"]', 'eclisses');
        await champA('#donnees input[data-chemin="v/combis/0/M"]', '120');
        const jp = await lireA();
        const kj = jp.corriger || { defauts: [], sols: [] };
        await onglet('resultat');
        await pg.screenshot({ path: path.join(OUT, `site_assemblages_eclisses_a_corriger_${fmt}.png`) });
        await onglet('donnees');
        verif(`assemblages · éclisses · ${fmt} : à M = 120 kN·m le joint saisi est « Non conforme » (124 %) ; le résultat s'ouvre sur « À corriger · résistance insuffisante », AVANT les vérifications : « avec vos M20 » « 36 M20 · semelles 2 × 3 · âme 3 × 2 » (88 %), puis la conseillée ★ « 34 M24 · semelles 2 × 2 · âme 3 × 3 » (86 %), chacune avec « Appliquer »${doigtA ? ' (44 px au doigt)' : ''}, dans la colonne`,
          !jp.gros && !!jp.bloc && jp.bloc.rouge && /^Non conforme · 124\s?%$/.test(jp.bloc.etat) && !!jp.corriger && kj.avant && kj.etat === 'résistance insuffisante' && !kj.defauts.length && !jp.predim
          && kj.sols.length === 2 && kj.sols[0].mot === 'avec vos M20' && !kj.sols[0].etoile && kj.sols[0].nom === '36 M20 · semelles 2 × 3 · âme 3 × 2' && /^88\s?%$/.test(kj.sols[0].taux)
          && kj.sols[1].mot === 'conseillée' && kj.sols[1].etoile && kj.sols[1].nom === '34 M24 · semelles 2 × 2 · âme 3 × 3' && /^86\s?%$/.test(kj.sols[1].taux)
          && kj.sols.every((x) => x.appliquer.t === 'Appliquer' && x.appliquer.chemin === 'solution' && x.appliquer.valeur === x.nom && x.appliquer.dedans && (!doigtA || x.appliquer.h >= 44)),
          JSON.stringify({ bloc: jp.bloc, corriger: jp.corriger }).slice(0, 900));
        await onglet('resultat');
        await pg.click('#resultat .asm-corr .asm-sol button[data-agir]');
        await calmeA();
        const jq = await lireA();
        const apJ = await pg.evaluate(() => { const v = (k) => { const e = document.querySelector(`#donnees [data-chemin="v/${k}"]`); return e ? e.value : null; };
          return { M: v('combis/0/M'), V: v('combis/0/V'), nr_s: v('nr_s'), prof_P: v('prof_P'), boulon: v('boulon_u'), ouvert: !!document.querySelector('.flyout.on.picker') }; });
        verif(`assemblages · éclisses · ${fmt} : « Appliquer » recopie la solution qui garde les M20 — « Conforme · 88 % », le bloc « À corriger » a disparu, le « Prédimensionnement » est revenu ; trois rangées de semelle ; les efforts (M = 120, V = 88), le profilé (HEA 280) et les boulons (M20) n'ont pas bougé`,
          !!jq.bloc && /^Conforme · 88\s?%$/.test(jq.bloc.etat) && jq.bloc.vert && !jq.corriger && jq.predim && apJ.M === '120' && apJ.V === '88' && apJ.nr_s === '3' && apJ.prof_P === 'HEA 280'
          && apJ.boulon === 'M20' && !apJ.ouvert, JSON.stringify({ bloc: jq.bloc, apJ }));
        // ---- une pince de 20 mm : le défaut nommé, sa limite, la retouche d'un appui
        await champA('#donnees input[data-chemin="v/e1_s"]', '20');
        const jr = await lireA();
        const kr = jr.corriger || { defauts: [], sols: [] };
        verif(`assemblages · éclisses · ${fmt} : une pince e1 de 20 mm : « À corriger · 1 défaut de géométrie » — « Tab. 3.3 — Semelles – e1 (bout du couvre-joint) », sa limite (20,0 mm < 1,2·d0 = 26,4 mm) et la retouche « e1 20 → 30 mm », dans la colonne${doigtA ? ', 44 px au doigt' : ''}`,
          !!jr.bloc && jr.bloc.rouge && /^Non conforme/.test(jr.bloc.etat) && !!jr.corriger && kr.avant && kr.etat === '1 défaut de géométrie' && kr.defauts.length === 1
          && kr.defauts[0].titre === 'Tab. 3.3 — Semelles – e1 (bout du couvre-joint)' && /20,0 mm < 1,2·d0 = 26,4 mm/.test(jr.texte)
          && JSON.stringify(kr.defauts[0].rets.map((r) => r.t)) === '["e1 20 → 30 mm"]' && kr.defauts[0].rets.every((r) => r.chemin === 'v/e1_s' && r.valeur === '30' && r.dedans && (!doigtA || r.h >= 44)),
          JSON.stringify({ bloc: jr.bloc, corriger: jr.corriger }).slice(0, 800));
        await onglet('resultat');
        await pg.click('#resultat .asm-ret[data-chemin="v/e1_s"]');
        await calmeA();
        const js = await lireA();
        const e1J = await pg.$eval('#donnees input[data-chemin="v/e1_s"]', (e) => e.value);
        verif(`assemblages · éclisses · ${fmt} : un appui sur « e1 20 → 30 mm » : le champ e1 des Données vaut 30, le joint est de nouveau « Conforme · 88 % », plus de bloc « À corriger »`,
          e1J === '30' && !!js.bloc && /^Conforme · 88\s?%$/.test(js.bloc.etat) && !js.corriger, JSON.stringify({ e1J, bloc: js.bloc, corriger: js.corriger }).slice(0, 400));
        if (fmt === 'pc') {
          // la note PDF du joint : la garde, le récapitulatif, puis SES trois pages (calcul · efforts dans les boulons et formules · plan)
          const [dlJ] = await Promise.all([pg.waitForEvent('download', { timeout: 180000 }), pg.click('.top [data-action="pdf"]')]);
          const fJ = path.join(OUT, 'site_assemblages_eclisses_note.pdf');
          await dlJ.saveAs(fJ);
          const cpJ = require('child_process');
          const tJ = netJ(cpJ.spawnSync('pdftotext', [fJ, '-'], { encoding: 'utf8', maxBuffer: 1 << 26 }).stdout);
          const pJ = +((cpJ.spawnSync('pdfinfo', [fJ], { encoding: 'utf8' }).stdout || '').match(/Pages:\s+(\d+)/) || [0, 0])[1];
          // (« \b » de JavaScript ne connaît pas « É » : pas de frontière de mot autour de « VÉRIFIÉ »)
          verif(`assemblages · éclisses · pc : la note PDF se télécharge — cinq pages (garde, récapitulatif, puis le joint : calcul, « EFFORTS DANS LES BOULONS · FORMULES », « PLAN DE PRINCIPE ») ; « VÉRIFIÉ », « η max » à 88 %, les 36 boulons M20, les efforts de la combinaison la plus chargée (MEd 120,00 kNm), le tableau des combinaisons et la résistance du joint`,
            pJ === 5 && /joint de continuité par éclisses boulonnées/.test(tJ) && /EFFORTS DANS LES BOULONS · FORMULES/.test(tJ) && /PLAN DE PRINCIPE/.test(tJ) && /VÉRIFIÉ/.test(tJ) && !/NON VÉRIFIÉ/.test(tJ)
            && /η max 88,\d\s?%/.test(tJ) && /36 boulons M20 8\.8/.test(tJ) && /MEd 120,00 kNm/.test(tJ) && /COMBINAISONS — EFFORTS À L'AXE DU JOINT/.test(tJ) && /Mj,Rd = [\d,]+ kNm/.test(tJ),
            JSON.stringify({ pages: pJ, long: tJ.length, eta: (tJ.match(/η max [\d,]+\s?%/) || [''])[0] }));
        }
        verif(`assemblages · ${fmt} : aucune erreur JavaScript`, !pg.erreurs.length, pg.erreurs.join(' | ').slice(0, 300));
      } catch (e) { verif(`assemblages · ${fmt} : le parcours va au bout`, false, String(e.message).split('\n')[0]); }
      await cx.close();
    }
  }

  // ---------------------------------------------------------------- le GÉNÉRATEUR SAF — la fondation de grue (14/11/2026)
  // Le module « Générateur SAF » (docs/saf/GENERATEUR_SAF.md) : à gauche les données, au centre le PLAN à l'échelle où
  // l'on joue — le châssis se déplace et se tourne à la souris et au doigt, une cote se tape, un clic sur le châssis ouvre
  // sa rubrique —, à droite la vérification rapide (σ max face à la limite, le tableau par k, « Proposer », l'export).
  // Le TÉMOIN — le moteur du dépôt, hors du navigateur — rejoue les mêmes pas : après chacun, la page dit ce qu'il dit
  // (le texte des résultats, les textes du plan). Les gestes du plan sont MESURÉS à l'écran : l'étiquette pendant le
  // geste, la valeur relâchée face aux pixels parcourus, la carte des contraintes PEINTE (l'image décodée, et la
  // capture de la dalle qui change quand on l'ôte). « Proposer » montre sa barre, puis son tableau ; « Exporter le SAF »
  // rend UN classeur, « Imprimer la note » la note PDF, et la ligne d'étapes les coche (lot 5) ; la carte Armatures, le
  // collage d'un tableau d'Excel dans les réactions, les notes SCIA jointes. Le lien avec « Rigidité du sol » (Reprendre) et les grues
  // enregistrées (le carnet du module, d'une note à l'autre) sont joués dans le même navigateur. Aux trois formats (PC,
  // tablette, téléphone) : chaque rubrique ouverte tour à tour, rien ne déborde, aucun nom coupé, chaque valeur lisible,
  // chaque bouton à 44 px au doigt, le plan à sa taille, et le châssis déplacé AU DOIGT.
  //   filtre « saf » ; « module:saf » le rejoue après le contrôle commun.
  if (!FILTRE || FILTRE === 'saf' || FILTRE === 'module:saf') {
    const cpS = require('child_process');
    const fsS = require('fs');
    const PYS = process.env.PYTHON || (fsS.existsSync('/usr/bin/python3.12') ? '/usr/bin/python3.12' : 'python3');
    await p.goto(`${BASE}/`);
    const MODS_S = await p.evaluate(async () => (await import('./js/modules.js')).MODULES);
    const PAGE_S = MODS_S.saf.page, PAGE_SOL = MODS_S.sol.page;
    const racineS = path.join(__dirname, '..', '..');
    const VIS = { visibilityProperty: true, opacityProperty: true };
    const JEUX = [[350, 440, 440, 350], [150, 150, 550, 550], [135, 100, 800, 135]];
    // les pas du témoin : [« modifier », le chemin, la valeur], [« choisir », le rôle, le nom] ou [« etat », l'état gardé, null]
    const TEMOIN_S = [
      'import html, json, re, sys',
      'sys.path.insert(0, sys.argv[1])',
      'from api_web import routeur as R',
      'def req(**k):',
      '    return json.loads(R.traiter(json.dumps(dict(module="saf", **k))))',
      'def nu(t):',
      '    return re.sub(r"\\s+", "", html.unescape(re.sub(r"<[^>]+>", "", t)))',
      'def lu(r):',
      '    return {"resultat": nu(r["resultat"]), "dessin": nu("|".join(re.findall(r"<text[^>]*>(.*?)</text>", r["vues"][0]["svg"], re.S))),',
      '            "message": r.get("message") or "", "niveau": r["resume"].get("niveau"), "taux": r["resume"].get("taux")}',
      'r = req(action="nouveau")',
      'out = [lu(r)]',
      'for action, a, b in json.loads(sys.argv[2]):',
      '    if action == "etat":',
      '        r = req(action="calculer", etat=a)',
      '    elif action == "choisir":',
      '        r = req(action="choisir", etat=r["etat"], role=a, nom=b)',
      '    else:',
      '        r = req(action="modifier", etat=r["etat"], chemin=a.split("/"), valeur=b)',
      '    assert r.get("ok"), (action, a, b, r.get("erreur"))',
      '    out.append(lu(r))',
      'print(json.dumps(out))',
    ].join('\n');
    const temoinS = (pas) => {
      const f = cpS.spawnSync(PYS, ['-c', TEMOIN_S, racineS, JSON.stringify(pas)], { encoding: 'utf8', cwd: racineS, maxBuffer: 1 << 26 });
      try { return JSON.parse(f.stdout.trim().split('\n').pop()); } catch (e) { return { erreur: String(f.stderr || '').slice(-300) }; }
    };
    // ce que la page montre, comme le témoin le dit (la marque « Module à vérifier » est posée par la page, pas par le moteur)
    const lireS = (pg) => pg.evaluate(() => {
      const nu = (t) => String(t || '').replace(/\s+/g, '');
      const r = document.querySelector('#resultat');
      let res = '';
      if (r) { const c = r.cloneNode(true); c.querySelectorAll('.et-verif').forEach((x) => x.remove()); res = c.textContent; }
      return { resultat: nu(res), dessin: nu([...document.querySelectorAll('#stage .view.on .draw svg text:not(.sf-etiq)')].map((t) => t.textContent).join('|')) };
    });
    const calmeS = async (pg) => { await pg.waitForTimeout(120); await pg.waitForFunction(() => !document.querySelector('.calcule.on'), null, { timeout: 120000 }); await pg.waitForTimeout(120); };
    const ouvrirRubS = async (pg, k) => {
      if (!(await pg.$eval(`#donnees .sec[data-sec="${k}"]`, (x) => x.classList.contains('open')))) await pg.click(`#donnees .sec[data-sec="${k}"] > .sechd`);
      await pg.waitForTimeout(160);
    };
    const champS = async (pg, chemin, valeur) => { const s = `#donnees input[data-chemin="${chemin}"]`; await pg.fill(s, String(valeur)); await pg.press(s, 'Enter'); await calmeS(pg); };
    const lireChampS = async (pg, chemin) => Number((await pg.inputValue(`#donnees input[data-chemin="${chemin}"]`)).replace(/\s/g, '').replace('−', '-').replace(',', '.'));
    // les réactions, saisies comme l'ingénieur : la rubrique ouverte, « + Jeu », quatre champs par jeu
    const reactionsS = async (pg, jeux) => {
      await ouvrirRubS(pg, 'grue');
      for (let j = 0; j < jeux.length; j++) {
        if (j > 0) { await pg.click('#donnees .sec[data-sec="grue"] .et-add[data-chemin="reactions/+"]'); await calmeS(pg); }
        for (let i = 0; i < 4; i++) await champS(pg, `reactions/${j}/P/${i}`, jeux[j][i]);
      }
    };
    const pasReactionsS = (jeux) => jeux.flatMap((P, j) => (j > 0 ? [['modifier', 'reactions/+', '1']] : []).concat(P.map((v, i) => ['modifier', `reactions/${j}/P/${i}`, String(v)])));
    const toastS = (pg) => pg.evaluate(() => { const t = document.getElementById('toast'); return { vu: !!t && !t.hidden && t.checkVisibility(), texte: t ? t.textContent : '', erreur: !!t && t.classList.contains('erreur') }; });
    // le plan, comme l'œil le voit : sa taille, sa place, la dalle (et son échelle à l'écran), les surfaces d'appui, la
    // carte (une image, à la place de la dalle), ses textes — ceux qui sortent du dessin ou se recouvrent sont nommés
    const planS = (pg) => pg.evaluate((VIS) => {
      const d = [...document.querySelectorAll('.view.on .draw')].find((e) => e.checkVisibility(VIS));
      const svg = d && d.querySelector(':scope > svg');
      if (!svg || !svg.checkVisibility(VIS)) return null;
      const r = svg.getBoundingClientRect(), z = d.getBoundingClientRect();
      const boite = (e) => { const b = e.getBoundingClientRect(); return { g: b.left, h: b.top, d: b.right, b: b.bottom, l: b.width, t: b.height }; };
      const dans = (b, c, tol = 1.5) => b.g >= c.g - tol && b.d <= c.d + tol && b.h >= c.h - tol && b.b <= c.b + tol;
      const dalle = svg.querySelector('.sf-dalle');
      const bd = dalle && dalle.checkVisibility(VIS) ? boite(dalle) : null;
      const appuis = [...svg.querySelectorAll('.sf-chassis .sf-appui')].filter((e) => e.checkVisibility(VIS)).map(boite);
      const img = svg.querySelector('.sf-carte image');
      const bi = img && img.checkVisibility(VIS) ? boite(img) : null;
      // (chaque texte est écrit deux fois au même endroit : son liseré blanc, puis lui — un seul texte pour l'œil)
      const textes = [...svg.querySelectorAll('text:not(.sf-etiq)')].filter((t) => t.checkVisibility(VIS) && t.getAttribute('fill') !== 'none')
        .map((t) => ({ t: t.textContent.trim(), r: t.getBoundingClientRect() }));
      const hors = textes.filter((x) => !(x.r.width > 0 && x.r.height > 0 && x.r.left >= r.left - 1 && x.r.right <= r.right + 1 && x.r.top >= r.top - 1 && x.r.bottom <= r.bottom + 1)).map((x) => x.t.slice(0, 30));
      const dessus = [];
      textes.forEach((a, i) => textes.slice(i + 1).forEach((q) => {
        if (Math.min(a.r.right, q.r.right) - Math.max(a.r.left, q.r.left) > 1 && Math.min(a.r.bottom, q.r.bottom) - Math.max(a.r.top, q.r.top) > 1) dessus.push(`${a.t.slice(0, 24)} / ${q.t.slice(0, 24)}`);
      }));
      const hs = textes.map((x) => x.r.height).filter((h) => h > 0).sort((a, b) => a - b);
      const poignee = svg.querySelector('.sf-poignee');
      return { l: Math.round(r.width), h: Math.round(r.height), zone: [Math.round(z.width), Math.round(z.height)],
        dedans: z.left >= -0.5 && z.right <= innerWidth + 0.5 && z.top >= -0.5 && r.left >= z.left - 1 && r.right <= z.right + 1 && r.top >= z.top - 1 && r.bottom <= z.bottom + 1,
        dalle: bd, appuis, appuisDedans: !!bd && appuis.every((a) => dans(a, bd)), carte: bi, carteSurDalle: !!bd && !!bi && Math.abs(bi.g - bd.g) < 3 && Math.abs(bi.d - bd.d) < 3
          && Math.abs(bi.h - bd.h) < 3 && Math.abs(bi.b - bd.b) < 3, href: img ? (img.getAttribute('href') || '').slice(0, 22) : '',
        poignee: poignee && poignee.checkVisibility(VIS) ? boite(poignee) : null, textes: textes.map((x) => x.t), hors, dessus,
        texte: hs.length ? Math.round(hs[Math.floor(hs.length / 2)] * 10) / 10 : null };
    }, VIS);
    // la carte est une IMAGE qui se décode (un PNG écrit par le moteur) : sa taille en pixels
    const imageS = (pg) => pg.evaluate(async () => {
      const img = document.querySelector('#stage .view.on .draw svg .sf-carte image');
      if (!img) return null;
      const i = new Image();
      i.src = img.getAttribute('href');
      try { await i.decode(); } catch (e) { return { erreur: String(e) }; }
      return { l: i.naturalWidth, h: i.naturalHeight };
    });
    // l'écran tel qu'il est : débordement, noms coupés, valeurs coupées dans leur champ, cibles trop petites au doigt,
    // champs sous 16 px au téléphone
    const etatS = (pg, tel) => pg.evaluate(([tel, VIS]) => {
      const vis = (e) => e.checkVisibility(VIS);
      const large = (e) => { const r = document.createRange(); r.selectNodeContents(e); return r.getBoundingClientRect().width; };
      const coupes = [...document.querySelectorAll('.prof > span:not(.leger), .el .l1 b, #resultat .et-bloc-t .n, #resultat .et-bloc-t .e, #resultat .verdict .gov b, .row > label > span:not(.sym), '
        + '.row2 > label > span, .seg button, .et-add, #donnees .sechd .tt, .mtabs button, #vues button, .sf-exp-b, .sf-tk th, .sf-cas b, .sf-grue-b')]
        .filter(vis).filter((e) => e.scrollWidth > e.clientWidth + 1 || large(e) > e.getBoundingClientRect().width + 0.01).map((e) => e.textContent.trim().slice(0, 40));
      const champs = [...document.querySelectorAll('#donnees .field input:not([type=checkbox])')].filter(vis).filter((e) => e.scrollWidth > e.clientWidth + 1).map((e) => `${e.dataset.chemin} « ${e.value} »`);
      const petites = [];
      if (tel || innerWidth < 1200) {
        for (const e of document.querySelectorAll('.top button, .top .btn, .mtop button, .mtabs button, .ctool button, .phead button, #donnees button, #resultat button, #resultat .el, #resultat label.sf-scia, '
          + '#resultat summary, .et-ent button, .mbar .btn')) {
          if (!vis(e)) continue;
          const r = e.getBoundingClientRect();
          if (r.width >= 1 && Math.min(r.width, r.height) < 43.5) petites.push(`${(e.className || e.tagName).toString().split(' ')[0] || e.tagName} « ${(e.textContent || e.title || '').trim().slice(0, 16)} » ${Math.round(r.width)}×${Math.round(r.height)}`);
        }
      }
      const petits = tel ? [...document.querySelectorAll('#donnees input:not([type=checkbox]), #donnees select, .panel.left .phead input, .et-ent select')].filter(vis)
        .filter((e) => parseFloat(getComputedStyle(e).fontSize) < 16).map((e) => `${e.dataset.chemin} ${getComputedStyle(e).fontSize}`) : [];
      return { deborde: document.documentElement.scrollWidth > innerWidth, coupes, champs, petites, petits };
    }, [tel, VIS]);
    const verdictS = (pg) => pg.evaluate((VIS) => {
      const v = [...document.querySelectorAll('#resultat .et-bloc[data-theme="0"] .el')].find((x) => x.checkVisibility(VIS));
      if (!v) return null;
      const c = v.querySelector('.pct') || v.querySelector('.et-mot'), r = v.getBoundingClientRect();
      return { texte: v.textContent.replace(/\s+/g, ' ').trim(), valeur: c ? c.textContent.replace(/\s+/g, ' ').trim() : '', niveau: c ? [...c.classList].filter((k) => k.length === 1).join('') : '',
        dedans: r.left >= -0.5 && r.right <= innerWidth + 0.5 };
    }, VIS);
    // le tableau par k est DÉPLIABLE dans la carte SOL (lot 4) : on le déplie avant de le lire
    const tableKS = async (pg) => {
      const ouvert = await pg.evaluate(() => { const d = document.querySelector('#resultat details[data-plan-volet="tablek"]'); return !d || d.open; });
      if (!ouvert) { await pg.click('#resultat details[data-plan-volet="tablek"] > summary'); await pg.waitForTimeout(150); }
    };
    const carteS = async (pg, valeur) => { await pg.selectOption('#stage .et-ent .sf-m-carte select', valeur); await calmeS(pg); };
    // une fenêtre de calcul ouverte : son texte, sa place dans l'écran
    const fenetreS = async (pg, selecteur) => {
      await pg.click(selecteur);
      await pg.waitForSelector('.flyout.on.calcul', { timeout: 10000 }).catch(() => {});
      await pg.waitForTimeout(200);
      const f = await pg.evaluate((VIS) => { const x = document.querySelector('.flyout.on.calcul'); if (!x || !x.checkVisibility(VIS)) return null; const r = x.getBoundingClientRect();
        return { texte: x.textContent.replace(/\s+/g, ' '), dedans: r.left >= -0.5 && r.right <= innerWidth + 0.5 && r.top >= -0.5 && r.bottom <= innerHeight + 0.5 }; }, VIS);
      await pg.keyboard.press('Escape');
      await pg.waitForTimeout(150);
      return f;
    };
    const centre = (b) => [b.g + b.l / 2, b.h + b.t / 2];
    // la place d'une surface d'appui DANS la dalle, en mètres depuis son coin haut-gauche (large : la largeur de la dalle
    // en mètres) — le plan peut se recadrer d'un calcul à l'autre, la dalle est le repère
    const dansDalle = (d, i, large) => { const k = d.dalle.l / large, [x, y] = centre(d.appuis[i]); return [(x - d.dalle.g) / k, (y - d.dalle.h) / k]; };

    // ================================================================ le PC : tout le parcours
    {
      const c = await b.newContext({ viewport: { width: 1440, height: 900 }, acceptDownloads: true });
      const g = await c.newPage();
      g.erreurs = [];
      g.on('pageerror', (e) => g.erreurs.push(e.message));
      g.on('console', (m) => { if (m.type() === 'error') g.erreurs.push(m.text().slice(0, 300)); });
      const pas = [];                                  // les pas joués jusqu'ici, pour le témoin
      // la page dit ce que le témoin dit après les pas joués (on attend jusqu'à 20 s que le résultat y soit ; puis on LIT)
      const parite = async () => {
        const t = temoinS(pas);
        const att = Array.isArray(t) ? t[t.length - 1] : null;
        if (!att) return { ok: false, detail: `pas de témoin : ${t && t.erreur}`, att: null };
        await g.waitForFunction((res) => { const r = document.querySelector('#resultat'); if (!r) return false; const k = r.cloneNode(true); k.querySelectorAll('.et-verif').forEach((x) => x.remove());
          return String(k.textContent || '').replace(/\s+/g, '') === res; }, att.resultat, { timeout: 20000 }).catch(() => {});
        const lu = await lireS(g);
        const ecarts = ['resultat', 'dessin'].filter((k) => lu[k] !== att[k]);
        const premier = (a, z) => { let k = 0; while (k < a.length && a[k] === z[k]) k += 1; return `à ${k} : page « ${a.slice(Math.max(0, k - 30), k + 50)} » · témoin « ${z.slice(Math.max(0, k - 30), k + 50)} »`; };
        return { ok: !ecarts.length, detail: ecarts.map((k) => `${k} ${premier(lu[k], att[k])}`).join(' ; ').slice(0, 500), att };
      };
      try {
        // ---- 0. une note de « Rigidité du sol » dans ce navigateur, pour « Reprendre » (§ 9 du cahier des charges)
        await pretEcran(g, { apres: await ouvrir(g, `${BASE}/${PAGE_SOL}?${new URLSearchParams({ nom: 'Sol du chantier', chantier: 'Essai SAF' })}`) });
        await calmeS(g);
        const kSol = await g.evaluate(() => (document.querySelector('#resultat .verdict') || { textContent: '' }).textContent.replace(/\s+/g, ' ').trim());
        // ---- 1. la note neuve
        await pretEcran(g, { apres: await ouvrir(g, `${BASE}/${PAGE_S}?${new URLSearchParams({ nom: 'Grue G1', chantier: 'Essai SAF' })}`) });
        await calmeS(g);
        const p0 = await parite();
        const v0 = await verdictS(g);
        const exp0 = await g.evaluate((VIS) => { const e = document.querySelector('#resultat .sf-exp-b'); const bas = document.querySelector('#resultat .sf-export');
          return e && e.checkVisibility(VIS) ? { eteint: e.disabled, annonce: e.hasAttribute('data-telecharger'), raison: bas.textContent.replace(/\s+/g, ' ').trim() } : null; }, VIS);
        verif('saf : la note neuve — la carte SOL dit le poids propre seul, « réactions à saisir » ; l\'export est ÉTEINT et dit pourquoi dessous (aucun jeu de réactions complet) ; la page dit ce que dit le témoin',
          p0.ok && !!v0 && /poids propre seul/i.test(v0.texte) && /réactions à saisir/.test(v0.texte) && !!exp0 && exp0.eteint && !exp0.annonce && /Aucun jeu de réactions complet/.test(exp0.raison),
          p0.detail || JSON.stringify({ v0, exp0 }));
        const d0 = await planS(g);
        verif('saf : le PLAN est dessiné — visible, à sa taille (500 × 400 au moins), dans sa toile et dans l\'écran ; la dalle, les quatre surfaces d\'appui DANS la dalle, les cotes L_x et L_y, P1 à P4 ; chaque texte dans le dessin, aucun sur un autre',
          !!d0 && d0.l >= 500 && d0.h >= 400 && d0.dedans && !!d0.dalle && d0.appuis.length === 4 && d0.appuisDedans && !d0.hors.length && !d0.dessus.length
          && d0.textes.filter((t) => t === '8,00').length === 2 && ['P1', 'P2', 'P3', 'P4'].every((t) => d0.textes.includes(t)), JSON.stringify(d0).slice(0, 600));
        await g.screenshot({ path: path.join(OUT, 'site_saf_neuve_pc.png') });
        // ---- 2. les trois jeux de réactions : la contrainte se compare à la limite, le tableau par k se remplit
        await reactionsS(g, JEUX);
        pas.push(...pasReactionsS(JEUX));
        const p1 = await parite();
        const v1 = await verdictS(g);
        await tableKS(g);
        const tk = await g.evaluate((VIS) => [...document.querySelectorAll('#resultat .sf-tk:not(.sf-tp) tbody tr')].filter((x) => x.checkVisibility(VIS)).map((tr) => ({
          k: tr.querySelector('.sf-lien').textContent.trim(), classe: tr.className, n: tr.querySelectorAll('td').length, scia: tr.querySelector('input[type=checkbox]').checked })), VIS);
        verif('saf : les trois jeux de réactions saisis — la carte SOL compare σ max à la limite (en kg/cm², le cas et le k qui gouvernent), son taux en rouge ; le tableau par k (dépliable) a ses cinq lignes '
          + '(k | σ max | w max | décollé | SCIA), 2 ; 5 ; 10 cochés, UNE ligne affichée ; la page dit ce que dit le témoin',
          p1.ok && !!v1 && /Contrainte de contact/.test(v1.texte) && /kg\/cm²/.test(v1.texte) && /> 0,50\s?kg\/cm²/.test(v1.texte) && /cas \S+ · k\s?=\s?[\d,]+/.test(v1.texte) && v1.niveau === 'r'
          && p1.att.niveau === 'r' && tk.length === 5 && tk.map((x) => x.k).join(' ') === '2 5 10 20 30' && tk.every((x) => x.n === 5) && tk.map((x) => x.scia).join() === 'true,true,true,false,false'
          && tk.filter((x) => /\bvu\b/.test(x.classe)).length === 1, p1.detail || JSON.stringify({ v1, tk }));
        const d1 = await planS(g);
        const im1 = await imageS(g);
        const clip = (bx) => ({ x: Math.max(0, Math.floor(bx.g)), y: Math.max(0, Math.floor(bx.h)), width: Math.ceil(bx.l), height: Math.ceil(bx.t) });
        const avecCarte = d1 && d1.dalle ? (await g.screenshot({ clip: clip(d1.dalle) })).length : 0;
        verif('saf : la CARTE des contraintes est peinte — une image (PNG du moteur) qui se décode, posée sur la dalle, à sa taille ; la légende et le maximum sont écrits (en kg/cm², l\'unité par défaut du lot 4) ; chaque texte dans le dessin, aucun sur un autre',
          !!d1 && !!im1 && im1.l >= 60 && im1.h >= 60 && d1.carteSurDalle && d1.href === 'data:image/png;base64,' && d1.textes.some((t) => /kg\/cm²/.test(t)) && !d1.hors.length && !d1.dessus.length,
          JSON.stringify({ im1, carte: d1 && d1.carte, dalle: d1 && d1.dalle, href: d1 && d1.href, hors: d1 && d1.hors, dessus: d1 && d1.dessus }).slice(0, 600));
        await g.screenshot({ path: path.join(OUT, 'site_saf_type_pc.png') });
        {
          const fautes = [];
          const rubs = await g.$$eval('#donnees .sec[data-sec]', (e) => e.map((x) => x.dataset.sec));
          for (const k of rubs) {
            await ouvrirRubS(g, k);
            const m = await etatS(g, false);
            for (const q of ['coupes', 'champs']) if (m[q].length) fautes.push(`rubrique ${k} · ${q} : ${m[q].join(', ')}`);
            if (m.deborde) fautes.push(`rubrique ${k} : la page déborde`);
          }
          verif('saf · pc : les quatre blocs (Dalle et sol, Grue et charges, Ferraillage, Options), ouverts tour à tour — rien ne déborde, aucun nom coupé, chaque valeur saisie se lit en entier dans son champ',
            rubs.join() === 'dalle,grue,armatures,options' && !fautes.length, `${rubs.join()} · ${fautes.join(' | ')}`.slice(0, 600));
          await ouvrirRubS(g, 'grue');
        }
        // « Sans carte » : la dalle redevient unie — la capture de la dalle pèse bien moins ; « Tassement » : une autre carte
        await carteS(g, 'aucune');
        pas.push(['modifier', 'vue/carte', 'aucune']);
        const dSans = await planS(g);
        const sansCarte = dSans && dSans.dalle ? (await g.screenshot({ clip: clip(dSans.dalle) })).length : 0;
        await carteS(g, 'w');
        pas[pas.length - 1] = ['modifier', 'vue/carte', 'w'];
        const pW = await parite();
        const dW = await planS(g);
        await g.screenshot({ path: path.join(OUT, 'site_saf_tassement_pc.png') });
        await carteS(g, 'sigma');
        pas.pop();
        verif('saf : « Sans carte » ôte l\'image (la capture de la dalle pèse au moins deux fois moins : la carte était bien à l\'écran) ; « Tassement » en peint une autre, en mm, et la page dit ce que dit le témoin',
          !!dSans && !dSans.carte && sansCarte > 0 && avecCarte > 2 * sansCarte && pW.ok && !!dW && dW.carteSurDalle && dW.textes.some((t) => /mm/.test(t)),
          pW.detail || JSON.stringify({ avecCarte, sansCarte, carte: dSans && dSans.carte }));
        // ---- 3. les fenêtres de détail : le verdict, un contrôle, le tableau des positions
        const f0 = await fenetreS(g, '#resultat .el.vc[data-calcul="s0"]');
        const f1 = await fenetreS(g, '#resultat .el.vc[data-calcul="s1"]');
        verif('saf : la ligne « Contrainte de contact » ouvre le détail par raideur de sol, une ligne de contrôle ouvre le détail des contrôles — dans l\'écran',
          !!f0 && f0.dedans && /MN\/m³/.test(f0.texte) && !!f1 && f1.dedans && /surfaces d'appui/.test(f1.texte), JSON.stringify({ f0: f0 && f0.texte.slice(0, 120), f1: f1 && f1.texte.slice(0, 120) }));
        // ---- 4. déplacer le châssis à la souris : l'étiquette suit, la valeur relâchée est celle des pixels parcourus
        const pxm = d1.dalle.l / 8;                                   // (la dalle fait 8,00 m de large : des pixels par mètre)
        const [ax, ay] = centre(d1.appuis[0]);
        await g.mouse.move(ax, ay);
        await g.mouse.down();
        // (0,50 m à droite, 0,30 m vers le bas : la grue reste dans la dalle ; vers le bas, la plaque passerait à 0,45 m du bord —
        // l'aimant « plaque à la distance mini » la retient à 0,50 m, e_y = −0,25 m ; à droite, aucun aimant n'est assez près)
        const gx = Math.round(0.50 * pxm), gy = Math.round(0.30 * pxm);
        await g.mouse.move(ax + gx / 2, ay + gy / 2, { steps: 4 });
        await g.mouse.move(ax + gx, ay + gy, { steps: 4 });
        const etiq = await g.evaluate((VIS) => { const e = document.querySelector('#stage .sf-etiq'); return e && e.checkVisibility(VIS) ? e.textContent : null; }, VIS);
        const enGeste = await g.evaluate(() => !!document.querySelector('#stage svg.sf-en-geste'));
        await g.screenshot({ path: path.join(OUT, 'site_saf_glisser_pc.png') });
        const t0 = Date.now();
        await g.mouse.up();
        await g.waitForFunction(() => !document.querySelector('#stage .sf-etiq'), null, { timeout: 10000 }).catch(() => {});
        await calmeS(g);
        const dtGlisser = Date.now() - t0 - 240;                      // (les deux attentes fixes de calmeS ôtées)
        await ouvrirRubS(g, 'grue');
        const ex = await lireChampS(g, 'grue/ex'), ey = await lireChampS(g, 'grue/ey');
        pas.push(['modifier', 'grue/position', [ex, ey]]);
        const p4 = await parite();
        const d4 = await planS(g);
        const [mx0, my0] = dansDalle(d1, 0, 8), [mx1, my1] = dansDalle(d4, 0, 8);
        const c4 = await g.evaluate((VIS) => [...document.querySelectorAll('#resultat .el.vc')].filter((x) => x.checkVisibility(VIS)).map((x) => x.textContent.replace(/\s+/g, ' ').trim()).find((t) => /^Distance au bord/.test(t)) || '', VIS);
        verif('saf : le châssis se DÉPLACE à la souris — pendant le geste l\'étiquette dit « ex = … ey = … » ; relâché : e_x = 0,50 m (les pixels parcourus, au pas de 5 cm), et e_y retenu '
          + 'à −0,25 m par l\'aimant « plaque à la distance mini » (0,30 m tirés : la plaque serait à 0,45 m du bord) ; la surface d\'appui est là où on l\'a lâchée dans la dalle, le contrôle '
          + '« Distance au bord » passe à « À vérifier » (0,25 m < 0,50 m, à droite), et la page dit ce que dit le témoin',
          p4.ok && enGeste && /^ex = 0,50 m\s+ey = −0,25 m$/.test(etiq || '') && ex === 0.5 && ey === -0.25 && Math.abs(mx1 - mx0 - ex) <= 0.03 && Math.abs(my1 - my0 + ey) <= 0.03
          && /À vérifier/.test(c4) && /0,25\s?m < 0,50\s?m/.test(c4), p4.detail || JSON.stringify({ etiq, ex, ey, pose: [mx1 - mx0, my1 - my0], c4, pxm, ms: dtGlisser }));
        console.log(`saf · durée : châssis relâché → résultat affiché ${dtGlisser} ms (cible du cahier des charges : 300 ms, sur la machine de l'ingénieur)`);
        // ---- 5. tourner : la poignée tirée, l'angle s'accroche à 45°
        const cx0 = (d4.appuis.reduce((s, a) => s + a.g + a.l / 2, 0)) / 4, cy0 = (d4.appuis.reduce((s, a) => s + a.h + a.t / 2, 0)) / 4;
        const [hx, hy] = centre(d4.poignee);
        const rayon = Math.hypot(hx - cx0, hy - cy0), a0 = Math.atan2(-(hy - cy0), hx - cx0), a1 = a0 + 88 * Math.PI / 180;
        await g.mouse.move(hx, hy);
        await g.mouse.down();
        for (const f of [0.25, 0.5, 0.75, 1]) await g.mouse.move(cx0 + rayon * Math.cos(a0 + (a1 - a0) * f), cy0 - rayon * Math.sin(a0 + (a1 - a0) * f), { steps: 3 });
        const etiqA = await g.evaluate(() => { const e = document.querySelector('#stage .sf-etiq'); return e ? e.textContent : null; });
        await g.mouse.up();
        await calmeS(g);
        const beta = await lireChampS(g, 'grue/beta');
        pas.push(['modifier', 'grue/beta', beta]);
        const p5 = await parite();
        verif('saf : le châssis se TOURNE par sa poignée — l\'étiquette dit l\'angle, et 88° tirés s\'accrochent à 90° ; les pieds ont tourné (P1 n\'est plus en haut à gauche) et la page dit ce que dit le témoin',
          p5.ok && beta === 90 && /^β = 90°$/.test(etiqA || ''), p5.detail || JSON.stringify({ etiqA, beta }));
        await g.screenshot({ path: path.join(OUT, 'site_saf_tourne_pc.png') });
        // ---- 6. une cote se tape : un clic sur « 8,00 » (L_x), le champ se pose dessus, 10 puis Entrée
        const cote = await g.evaluate((VIS) => { const t = [...document.querySelectorAll('#stage .view.on svg text.sf-clic')].filter((e) => e.checkVisibility(VIS))
          .map((e) => ({ d: JSON.parse(e.dataset.planCote), r: e.getBoundingClientRect() })).find((x) => x.d.chemin === 'dalle/Lx'); return t ? { x: t.r.left + t.r.width / 2, y: t.r.top + t.r.height / 2 } : null; }, VIS);
        await g.mouse.click(cote.x, cote.y);
        await g.waitForSelector('.sf-saisie', { timeout: 5000 }).catch(() => {});
        const saisie = await g.evaluate((VIS) => { const e = document.querySelector('.sf-saisie'); if (!e || !e.checkVisibility(VIS)) return null; const r = e.getBoundingClientRect();
          return { x: r.left + r.width / 2, y: r.top + r.height / 2, valeur: e.value, actif: document.activeElement === e }; }, VIS);
        await g.keyboard.type('10');
        await g.keyboard.press('Enter');
        await calmeS(g);
        pas.push(['modifier', 'dalle/Lx', '10']);
        const p6 = await parite();
        const d6 = await planS(g);
        verif('saf : une cote se TAPE — un clic sur « 8,00 » pose un champ sur elle, prêt à écrire ; 10 puis Entrée : la dalle fait 10,00 × 8,00 m à l\'écran (sa largeur vaut 1,25 fois sa hauteur) et la page dit ce que dit le témoin',
          p6.ok && !!saisie && saisie.actif && Math.hypot(saisie.x - cote.x, saisie.y - cote.y) < 30 && !!d6 && Math.abs(d6.dalle.l / d6.dalle.t - 1.25) < 0.02 && d6.textes.includes('10,00'),
          p6.detail || JSON.stringify({ saisie, cote, dalle: d6 && d6.dalle }));
        // ---- 7. un clic sur le châssis ouvre sa rubrique ; le sélecteur des châssis, la recherche, un choix
        await ouvrirRubS(g, 'dalle');
        const [qx, qy] = centre(d6.appuis[1]);
        await g.mouse.click(qx, qy);
        await g.waitForTimeout(250);
        const rubrique = await g.evaluate(() => { const s = document.querySelector('#donnees .sec.open'); return s ? s.dataset.sec : null; });
        await g.click('#donnees [data-pk="chassis"]');
        await g.waitForSelector('.flyout.on.picker .pk-row', { timeout: 60000 });
        const lignes = await g.$$eval('.flyout.on.picker .pk-row', (rs) => rs.length);
        await g.fill('.flyout.on.picker .pk-cherche', '132');
        await g.waitForTimeout(200);
        const filtrees = await g.$$eval('.flyout.on.picker .pk-row', (rs, VIS) => rs.filter((r) => r.checkVisibility(VIS)).map((r) => r.dataset.choix), VIS);
        await g.screenshot({ path: path.join(OUT, 'site_saf_selecteur_pc.png') });
        if (filtrees.length) await g.click(`.flyout.on.picker .pk-row[data-choix="${filtrees[0]}"]`);
        await calmeS(g);
        pas.push(['choisir', 'chassis', filtrees[0] || '']);
        const p7 = await parite();
        const ch7 = await g.evaluate((VIS) => { const bt = document.querySelector('#donnees [data-pk="chassis"]'); const on = document.querySelector('#donnees [data-chemin="grue/appuis"].on');
          return { nom: bt && bt.checkVisibility(VIS) ? bt.textContent.replace(/\s+/g, ' ').trim() : null, appuis: on ? on.dataset.valeur : null }; }, VIS);
        verif('saf : un clic sur le châssis du plan ouvre la rubrique « Grue » ; le sélecteur liste la bibliothèque (plus de vingt lignes), « 132 » n\'en laisse qu\'une, et la choisir pose le châssis '
          + 'et ses appuis RÉELS ; la page dit ce que dit le témoin',
          p7.ok && rubrique === 'grue' && lignes >= 21 && filtrees.length === 1 && /132 HC/.test(filtrees[0]) && /132 HC/.test(ch7.nom || '') && ch7.appuis === 'reels',
          p7.detail || JSON.stringify({ rubrique, lignes, filtrees, ch7 }));
        // ---- 8. le tableau par k : un clic sur un k l'affiche ; une case SCIA de plus, un fichier de plus à l'export
        await tableKS(g);
        await g.click('#resultat .sf-tk:not(.sf-tp) .sf-lien[data-valeur="30.0"]');
        await calmeS(g);
        pas.push(['modifier', 'vue/k', '30.0']);
        const p8 = await parite();
        const k8 = await g.evaluate(() => ({ vu: [...document.querySelectorAll('#resultat .sf-tk:not(.sf-tp) tbody tr.vu .sf-lien')].map((x) => x.textContent.trim()).join(),
          menu: (document.querySelector('#stage .et-ent select[data-chemin="vue/k"]') || { value: null }).value }));
        await tableKS(g);
        await g.click('#resultat input[data-chemin="sol/k/3/scia"]');
        await calmeS(g);
        pas.push(['modifier', 'sol/k/3/scia', true]);
        const p8b = await parite();
        const bouton8 = await g.evaluate(() => { const e = document.querySelector('#resultat .sf-exp-b'); return e ? { texte: e.textContent.replace(/\s+/g, ' ').trim(), eteint: e.disabled } : null; });
        verif('saf : un clic sur « 30 » du tableau affiche ce k sur le plan (sa ligne marquée, le menu du plan le dit) ; cocher « SCIA » pour k = 20 garde UN seul bouton « Exporter le SAF » (un SAF, '
          + 'le premier k coché) ; la page dit ce que dit le témoin',
          p8.ok && p8b.ok && k8.vu === '30' && k8.menu === '30.0' && !!bouton8 && !bouton8.eteint && /^Exporter le SAF$/.test(bouton8.texte), p8.detail || p8b.detail || JSON.stringify({ k8, bouton8 }));
        // ---- 9. « Reprendre » : les k d'une note de « Rigidité du sol » de ce navigateur
        await ouvrirRubS(g, 'dalle');
        await g.click('#donnees [data-reprendre]');
        await g.waitForSelector('.sf-notes', { timeout: 5000 }).catch(() => {});
        const offertes = await g.$$eval('.sf-notes [data-note]', (bs) => bs.map((x) => x.textContent.replace(/\s+/g, ' ').trim()));
        await g.screenshot({ path: path.join(OUT, 'site_saf_reprendre_pc.png') });
        if (offertes.length) await g.click('.sf-notes [data-note]');
        await calmeS(g);
        const repris = await g.evaluate((VIS) => { const e = document.querySelector('#donnees .sf-repris'); return { texte: e && e.checkVisibility(VIS) ? e.textContent.replace(/\s+/g, ' ').trim() : null,
          k: [...document.querySelectorAll('#donnees .sf-kp input[data-chemin^="sol/k/"][data-chemin$="/k"]')].map((x) => x.value),
          scia: [...document.querySelectorAll('#donnees .sf-kp input[data-chemin^="sol/k/"][data-chemin$="/scia"]')].map((x) => x.checked) }; }, VIS);
        verif('saf : « Reprendre » liste la note « Sol du chantier » de ce navigateur ; choisie, ses valeurs de k remplacent celles de la fondation, toutes cochées « SCIA », et la rubrique dit d\'où elles viennent',
          offertes.length === 1 && /Sol du chantier/.test(offertes[0]) && /Repris de Sol du chantier/.test(repris.texte || '') && repris.k.length >= 1 && repris.k.length <= 2
          && repris.scia.every(Boolean) && repris.scia.length === repris.k.length, JSON.stringify({ offertes, repris, kSol }));
        // ---- 10. « Proposer » : la barre de progression, le tableau, la meilleure ligne appliquée
        await ouvrirRubS(g, 'options');
        await champS(g, 'options/h_max', '0,8');
        await champS(g, 'options/h_min', '0,5');
        await champS(g, 'options/h_pas', '0,15');
        const tP = Date.now();
        await g.click('#resultat [data-suite]');
        const barre = await g.waitForSelector('#resultat .sf-prog', { timeout: 10000 }).then(() => true).catch(() => false);
        const progres = await g.evaluate((VIS) => { const e = document.querySelector('#resultat .sf-prog'); const t = document.querySelector('#resultat .sf-prog-t');
          return e && e.checkVisibility(VIS) ? { texte: t ? t.textContent : '', arret: !!e.querySelector('[data-suite-arret]') } : null; }, VIS);
        await g.waitForFunction(() => !document.querySelector('#resultat .sf-prog') && document.querySelector('#sf-prop-t tr.best'), null, { timeout: 600000 }).catch(() => {});
        await calmeS(g);
        const sProposer = Math.round((Date.now() - tP) / 100) / 10;
        const prop = await g.evaluate((VIS) => [...document.querySelectorAll('#sf-prop-t tbody tr')].filter((x) => x.checkVisibility(VIS)).map((tr) => ({ classe: tr.className, texte: tr.textContent.replace(/\s+/g, ' ').trim() })), VIS);
        await g.screenshot({ path: path.join(OUT, 'site_saf_proposer_pc.png') });
        const vAvant = await verdictS(g);
        if (prop.some((x) => /\bbest\b/.test(x.classe))) await g.click('#sf-prop-t tr.best .sf-lien');
        await calmeS(g);
        const vApres = await verdictS(g);
        verif('saf : « Proposer » montre sa barre de progression (« i / n », « Arrêter »), puis son tableau — une ligne par épaisseur (h | dalle | σ max | béton), la plus petite en béton mise en évidence ; '
          + 'un clic l\'APPLIQUE : la contrainte passe sous la limite',
          barre && !!progres && progres.arret && prop.length === 3 && prop.filter((x) => /\bbest\b/.test(x.classe)).length === 1 && !!vAvant && vAvant.niveau === 'r' && !!vApres
          && ['p', 'f'].includes(vApres.niveau) && /≤ 0,50\s?kg\/cm²/.test(vApres.texte), JSON.stringify({ barre, progres, prop, avant: vAvant && vAvant.texte, apres: vApres && vApres.texte, s: sProposer }).slice(0, 700));
        console.log(`saf · durée : « Proposer », trois épaisseurs, ${sProposer} s`);
        await g.screenshot({ path: path.join(OUT, 'site_saf_applique_pc.png') });
        // ---- 11. lot 5 : « Exporter le SAF » rend UN classeur ; « Imprimer la note » la note PDF ; la ligne d'étapes les coche
        const etapesS = (pg) => pg.evaluate(() => [...document.querySelectorAll('#resultat .et-etapes li')].map((li) => `${li.querySelector('.t').textContent.trim()}${li.classList.contains('fait') ? '+' : '-'}`).join(' '));
        const LIRE_FICHIER = ['import json, sys, zipfile, subprocess', 'f = sys.argv[1]', 'o = open(f, "rb").read()', 'x = {"octets": len(o), "pdf": o[:5] == b"%PDF-", "classeur": False, "pages": 0}',
          'try:', '    x["classeur"] = "xl/workbook.xml" in zipfile.ZipFile(f).namelist()', 'except Exception:', '    pass',
          'if x["pdf"]:', '    t = subprocess.run(["pdfinfo", f], capture_output=True, text=True).stdout', '    x["pages"] = int([l for l in t.splitlines() if l.startswith("Pages:")][0].split()[1])',
          '    x["texte"] = " ".join(subprocess.run(["pdftotext", f, "-"], capture_output=True, text=True).stdout.split())[-300:]', 'print(json.dumps(x))'].join('\n');
        const lireFichierS = (f) => { const r = cpS.spawnSync(PYS, ['-c', LIRE_FICHIER, f], { encoding: 'utf8' }); try { return JSON.parse(r.stdout.trim().split('\n').pop()); } catch (e) { return { erreur: String(r.stderr || '').slice(-200) }; } };
        const et0 = await etapesS(g);
        const tE = Date.now();
        const [dl] = await Promise.all([g.waitForEvent('download', { timeout: 300000 }), g.click('#resultat .sf-exp-b[data-telecharger="saf"]')]);
        const fSaf = path.join(OUT, 'site_saf_export.xlsx');
        await dl.saveAs(fSaf);
        await calmeS(g);
        const sExport = Math.round((Date.now() - tE) / 100) / 10;
        const xSaf = lireFichierS(fSaf);
        const et1 = await etapesS(g);
        const [dn] = await Promise.all([g.waitForEvent('download', { timeout: 300000 }), g.click('#resultat button[data-telecharger="note_pdf"]')]);
        const fNote = path.join(OUT, 'site_saf_note.pdf');
        await dn.saveAs(fNote);
        await calmeS(g);
        const xNote = lireFichierS(fNote);
        const et2 = await etapesS(g);
        verif('saf · lot 5 : « Exporter le SAF » rend UN classeur (.xlsx, au nom du projet : « Essai SAF.xlsx ») et coche l\'étape « SAF » ; « Imprimer la note » rend la note de calcul PDF '
          + '(« Note de calcul - Grue G1.pdf ») et coche l\'étape « Note » ; les étapes « Données » et « Vérification » l\'étaient déjà',
          dl.suggestedFilename() === 'Essai SAF.xlsx' && xSaf.classeur && xSaf.octets > 8000 && dn.suggestedFilename() === 'Note de calcul - Grue G1.pdf' && xNote.pdf && xNote.pages >= 6
          && /^Données\+ Vérification\+ SAF- Efforts SCIA- Note-$/.test(et0) && /^Données\+ Vérification\+ SAF\+ Efforts SCIA- Note-$/.test(et1) && /SAF\+ Efforts SCIA- Note\+$/.test(et2),
          JSON.stringify({ saf: dl.suggestedFilename(), xSaf, note: dn.suggestedFilename(), pages: xNote.pages, et0, et1, et2, s: sExport }).slice(0, 700));
        // « Joindre les notes SCIA » : un PDF choisi va à la fin de la note
        const fScia = path.join(OUT, 'site_saf_scia_essai.pdf');
        cpS.spawnSync(PYS, ['-c', ['import sys', 'from reportlab.pdfgen import canvas', 'c = canvas.Canvas(sys.argv[1])', 'c.drawString(72, 720, "NOTE SCIA ESSAI")', 'c.showPage()', 'c.save()'].join('\n'), fScia], { encoding: 'utf8' });
        const [fc] = await Promise.all([g.waitForEvent('filechooser', { timeout: 10000 }), g.click('#resultat [data-joindre]')]);
        const [dj] = await Promise.all([g.waitForEvent('download', { timeout: 300000 }), fc.setFiles(fScia)]);
        const fJ = path.join(OUT, 'site_saf_note_scia.pdf');
        await dj.saveAs(fJ);
        await calmeS(g);
        const xJ = lireFichierS(fJ);
        verif('saf · lot 5 : « Joindre les notes SCIA » — le PDF choisi est ajouté à la FIN de la note (une page de plus, la dernière est la sienne)',
          xJ.pdf && xJ.pages === xNote.pages + 1 && /NOTE SCIA ESSAI/.test(xJ.texte || ''), JSON.stringify({ xJ, n: xNote.pages }).slice(0, 400));
        // ---- 11 bis. lot 5 : les cartes de la colonne ; la carte « Armatures » (Bas · Haut) ; le collage d'un tableau d'Excel
        // (les pas 9 et 10 — « Reprendre », « Proposer » appliqué — ne sont pas des pas du témoin ; il repart donc de l'état que
        // la note GARDE dans ce navigateur : la page calculée par le moteur embarqué dit-elle ce que dit le serveur ?)
        const etat11 = await g.evaluate(() => { try { const id = new URLSearchParams(location.search).get('note');
          const n = JSON.parse(localStorage.getItem('stab.notes.v1') || '{}')[id]; return n ? n.etat : null; } catch (e) { return null; } });
        pas.length = 0;
        pas.push(['etat', etat11, null]);
        fsS.writeFileSync(path.join(OUT, 'saf_etat_11bis.json'), JSON.stringify(etat11));
        const blocs5 = await g.$$eval('#resultat .et-bloc .et-bloc-t .n', (xs) => xs.map((x) => x.textContent.trim()));
        await carteS(g, 'armatures');
        pas.push(['modifier', 'vue/carte', 'armatures']);
        const pA = await parite();
        const arm = (pg) => pg.evaluate((VIS) => { const svg = document.querySelector('#stage .view.on .draw svg');
          return { renforts: svg ? [...svg.querySelectorAll('.sf-renfort')].filter((e) => e.checkVisibility(VIS)).length : 0, reperes: svg ? [...svg.querySelectorAll('.sf-reperes text')].filter((t) => t.getAttribute('fill') !== 'none').map((t) => t.textContent) : [],
            faces: [...document.querySelectorAll('#stage .et-ent button[data-chemin="vue/face"]')].map((b) => `${b.textContent.trim()}${b.classList.contains('on') ? '+' : ''}`).join(' '),
            listes: document.querySelectorAll('#stage .et-ent select[data-chemin="vue/cas"], #stage .et-ent select[data-chemin="vue/k"]').length }; }, VIS);
        const aBas = await arm(g);
        const dA = await planS(g);
        await g.screenshot({ path: path.join(OUT, 'site_saf_armatures_pc.png') });
        await g.click('#stage .et-ent button[data-chemin="vue/face"][data-valeur="sup"]');
        await calmeS(g);
        pas.push(['modifier', 'vue/face', 'sup']);
        const pH = await parite();
        const aHaut = await arm(g);
        await g.screenshot({ path: path.join(OUT, 'site_saf_armatures_haut_pc.png') });
        await carteS(g, 'sigma');
        pas.length = 1;
        verif('saf · lot 5 : les cartes Sol, Équilibre, Contrôles, Armatures ; la carte « Armatures » peint le principe — Bas : les renforts et leurs repères « R1 · n Ø… », la barre du centre '
          + 'dit « Bas · Haut » à la place des listes cas et k ; Haut : les renforts du haut — ici AUCUN (le treillis Ø12 e 15 reprend le moment du haut, le témoin le dit), et aucun repère du bas n\'y reste ; '
          + 'le plan dans sa toile, aucun texte dehors ; à chaque pas la page dit ce que dit le témoin',
          ['Sol', 'Équilibre', 'Contrôles', 'Armatures'].every((x) => blocs5.includes(x)) && pA.ok && aBas.renforts > 0 && aBas.reperes.some((t) => /^R\d+ · \d+ Ø\d+$/.test(t))
          && aBas.faces === 'Bas+ Haut' && aBas.listes === 0 && !!dA && dA.dedans && !dA.hors.length && pH.ok && aHaut.faces === 'Bas Haut+' && aHaut.renforts === 0
          && !aHaut.reperes.some((t) => aBas.reperes.includes(t)),
          pA.detail || pH.detail || JSON.stringify({ blocs5, aBas, aHaut, hors: dA && dA.hors }).slice(0, 700));
        // le collage : un tableau copié dans Excel (tabulations, une ligne par jeu) collé dans P1 du jeu 1 remplit les jeux
        await ouvrirRubS(g, 'grue');
        await g.evaluate(() => { const i = document.querySelector('#donnees input[data-coller="reactions/coller/0/0"]'); const dt = new DataTransfer();
          dt.setData('text/plain', '360\t440\t440\t360\n150\t150\t550\t550\n135\t100\t800\t135'); i.focus();
          i.dispatchEvent(new ClipboardEvent('paste', { clipboardData: dt, bubbles: true, cancelable: true })); });
        await calmeS(g);
        pas.push(['modifier', 'reactions/coller/0/0', '360\t440\t440\t360\n150\t150\t550\t550\n135\t100\t800\t135']);
        const pColle = await parite();
        const ditColle = await toastS(g);
        // (lot B, point 24 — le harnais suit — B5 b3b9fcf, js/commun.js : un champ « vide = automatique », P1 en est un, se
        //  VIDE aussi quand on y entre, sa valeur en gris) le collage a laissé P1 actif, et la réponse du calcul l'y remet :
        //  vidé. Le toast lu d'abord, on QUITTE le champ, comme l'ingénieur, avant de lire ce que l'œil voit — la valeur
        //  revient, rien n'est envoyé
        await g.evaluate(() => { const a = document.activeElement; if (a && a.matches('#donnees input')) a.blur(); });
        await g.waitForTimeout(150);
        const rColle = await g.$$eval('#donnees input[data-chemin^="reactions/"][data-chemin*="/P/"]', (xs) => xs.map((x) => x.value).join(' '));
        verif('saf · lot 5 : un tableau copié dans Excel, collé dans P1 du premier jeu, remplit les trois jeux en une fois (« 3 jeux collés ») ; la page dit ce que dit le témoin',
          pColle.ok && rColle === '360 440 440 360 150 150 550 550 135 100 800 135' && /3 jeux collés/.test(ditColle.texte), pColle.detail || JSON.stringify({ rColle, ditColle }));
        // (on recolle les jeux du parcours : l'étape 12 enregistre la grue et les retrouve dans une autre note)
        await g.evaluate((txt) => { const i = document.querySelector('#donnees input[data-coller="reactions/coller/0/0"]'); const dt = new DataTransfer();
          dt.setData('text/plain', txt); i.dispatchEvent(new ClipboardEvent('paste', { clipboardData: dt, bubbles: true, cancelable: true })); }, JEUX.map((j) => j.join('\t')).join('\n'));
        await calmeS(g);
        pas.length = 0;
        // ---- 12. les grues enregistrées : gardée ici, offerte dans une AUTRE note (le carnet du module, dans ce navigateur)
        await ouvrirRubS(g, 'grue');
        await g.click('#donnees [data-chemin="carnet/garder"]');
        await calmeS(g);
        const dit12 = await toastS(g);
        const gardees = await g.$$eval('#donnees .sf-grue-b', (bs) => bs.map((x) => x.textContent.trim()));
        await pretEcran(g, { apres: await ouvrir(g, `${BASE}/${PAGE_S}?${new URLSearchParams({ nom: 'Grue G2', chantier: 'Autre chantier' })}`) });
        await calmeS(g);
        await ouvrirRubS(g, 'grue');
        const offertes12 = await g.$$eval('#donnees .sf-grue-b', (bs, VIS) => bs.filter((x) => x.checkVisibility(VIS)).map((x) => x.textContent.trim()), VIS);
        if (offertes12.length) await g.click('#donnees .sf-grue-b');
        await calmeS(g);
        const ch12 = await g.evaluate(() => { const bt = document.querySelector('#donnees [data-pk="chassis"]'); return bt ? bt.textContent.replace(/\s+/g, ' ').trim() : null; });
        await ouvrirRubS(g, 'grue');
        const r12 = await g.$$eval('#donnees input[data-chemin^="reactions/"][data-chemin*="/P/"]', (xs) => xs.map((x) => x.value).join(' '));
        const v12 = await verdictS(g);
        verif('saf : « Enregistrer cette grue » la garde (un message le dit) ; dans une AUTRE note, d\'un autre chantier, elle est offerte ; la reprendre pose son châssis et ses trois jeux de réactions — le calcul part aussitôt',
          dit12.vu && /enregistrée/.test(dit12.texte) && gardees.length === 1 && offertes12.join() === gardees.join() && /132 HC/.test(ch12 || '') && r12 === JEUX.flat().join(' ')
          && !!v12 && /Contrainte de contact/.test(v12.texte), JSON.stringify({ dit12, gardees, offertes12, ch12, r12, v12: v12 && v12.texte }));
        // ---- 13. le contour : la forme « Contour », un sommet tiré, deux appuis sur un bord qui en ajoutent un
        await ouvrirRubS(g, 'dalle');
        await g.click('#donnees [data-chemin="dalle/forme"][data-valeur="contour"]');
        await calmeS(g);
        const som0 = await g.evaluate((VIS) => [...document.querySelectorAll('#stage .view.on svg .sf-sommet')].filter((e) => e.checkVisibility(VIS)).map((e) => { const r = e.getBoundingClientRect(); return [r.left + r.width / 2, r.top + r.height / 2]; }), VIS);
        const s2 = som0[2] || [0, 0];
        await g.mouse.move(s2[0], s2[1]);
        await g.mouse.down();
        await g.mouse.move(s2[0] - 40, s2[1] + 3, { steps: 4 });
        await g.mouse.move(s2[0] - 80, s2[1] + 5, { steps: 4 });
        await g.mouse.up();
        await calmeS(g);
        const som1 = await g.$$eval('#donnees .sf-som input[data-sorte="nombre"]', (xs) => xs.map((x) => x.value));
        const bord = await g.evaluate((VIS) => { const e = [...document.querySelectorAll('#stage .view.on svg .sf-bord')].find((x) => x.checkVisibility(VIS)); if (!e) return null; const r = e.getBoundingClientRect();
          return [r.left + r.width * 0.4, r.top + r.height / 2]; }, VIS);
        if (bord) { await g.mouse.click(bord[0], bord[1]); await g.waitForTimeout(120); await g.mouse.click(bord[0], bord[1]); }
        await calmeS(g);
        const nSom = await g.evaluate((VIS) => [...document.querySelectorAll('#stage .view.on svg .sf-sommet')].filter((e) => e.checkVisibility(VIS)).length, VIS);
        const d13 = await planS(g);
        await g.screenshot({ path: path.join(OUT, 'site_saf_contour_pc.png') });
        verif('saf : la dalle en « Contour » — quatre sommets à tirer ; un sommet tiré change ses coordonnées dans la rubrique ; deux appuis sur un bord ajoutent un sommet (cinq) ; le plan reste dans sa toile, '
          + 'chaque texte dans le dessin, aucun sur un autre',
          som0.length === 4 && som1.length === 8 && nSom === 5 && !!d13 && d13.dedans && !d13.hors.length && !d13.dessus.length, JSON.stringify({ som0: som0.length, som1, nSom, hors: d13 && d13.hors, dessus: d13 && d13.dessus }).slice(0, 500));
      } catch (e) { verif('saf : le parcours du PC va au bout', false, String(e.message).split('\n')[0]); }
      verif('saf : aucune erreur JavaScript (PC)', !g.erreurs.length, g.erreurs.join(' | ').slice(0, 300));
      await c.close();
    }

    // ================================================================ la tablette et le téléphone : au doigt
    for (const [fmt, w, h, tel] of [['tablette', 820, 1180, false], ['tab1024', 1024, 768, false], ['iphone13', 390, 844, true]]) {
      const cx = await b.newContext({ viewport: { width: w, height: h }, deviceScaleFactor: 2, isMobile: tel, hasTouch: true, acceptDownloads: true });
      const pg = await cx.newPage();
      pg.erreurs = [];
      pg.on('pageerror', (e) => pg.erreurs.push(e.message));
      pg.on('console', (m) => { if (m.type() === 'error') pg.erreurs.push(m.text().slice(0, 300)); });
      try {
        await pretEcran(pg, { apres: await ouvrir(pg, `${BASE}/${PAGE_S}?${new URLSearchParams({ nom: `Grue ${fmt}`, chantier: 'Formats' })}`) });
        await calmeS(pg);
        if (tel) { await pg.click('.mtabs [data-onglet="donnees"]'); await pg.waitForTimeout(200); }
        await reactionsS(pg, JEUX.slice(0, 2));
        // une dalle de 10 × 10 m et des plots coulés en place (2 × 2 m sous chaque pied) : la rubrique « Grue » est pleine, et
        // la grue peut se déplacer sans qu'un plot sorte de la dalle
        await ouvrirRubS(pg, 'dalle');
        await champS(pg, 'dalle/Lx', '10');
        await champS(pg, 'dalle/Ly', '10');
        await ouvrirRubS(pg, 'grue');
        await pg.click('#donnees [data-chemin="grue/plots/type"][data-valeur="coule"]');
        await calmeS(pg);
        // chaque rubrique des données, ouverte l'une après l'autre (l'accordéon n'en montre qu'une)
        const fautes = [];
        const noter = (ou, m) => { for (const k of ['coupes', 'champs', 'petites', 'petits']) if (m[k].length) fautes.push(`${ou} · ${k} : ${m[k].join(', ')}`); if (m.deborde) fautes.push(`${ou} : la page déborde`); };
        const rubs = await pg.$$eval('#donnees .sec[data-sec]', (e) => e.map((x) => x.dataset.sec));
        for (const k of rubs) {
          await ouvrirRubS(pg, k);
          noter(`rubrique ${k}`, await etatS(pg, tel));
          if (tel && ['dalle', 'grue', 'armatures', 'options'].includes(k)) await pg.screenshot({ path: path.join(OUT, `site_saf_${fmt}_donnees_${k}.png`) });
        }
        await ouvrirRubS(pg, 'dalle');
        if (tel) {
          for (const o of ['dessin', 'resultat']) {
            await pg.click(`.mtabs [data-onglet="${o}"]`);
            await pg.waitForTimeout(250);
            noter(`onglet ${o}`, await etatS(pg, tel));
            await pg.screenshot({ path: path.join(OUT, `site_saf_${fmt}_${o}.png`) });
          }
          await pg.click('.mtabs [data-onglet="dessin"]');
          await pg.waitForTimeout(250);
        } else {
          noter('écran', await etatS(pg, tel));
          await pg.screenshot({ path: path.join(OUT, `site_saf_${fmt}.png`) });
        }
        verif(`saf · ${fmt} : dans chacun des quatre blocs${tel ? ' et chaque onglet' : ''}, rien ne déborde, aucun nom coupé, chaque valeur saisie se lit en entier dans son champ, chaque bouton vu à 44 px au doigt${tel ? ', chaque champ à 16 px au moins' : ''}`,
          rubs.length === 4 && !fautes.length, fautes.join(' | ').slice(0, 700));
        // (lot 4 : au téléphone, la barre du dessin ne passait pas à la ligne — les menus tombaient à « C… », « E… » ; on
        // MESURE la largeur du texte choisi, dans la police du menu, contre la place que le menu lui laisse)
        const menus = await pg.evaluate((VIS) => [...document.querySelectorAll('#stage .sf-barre select')].filter((s) => s.checkVisibility(VIS)).map((s) => {
          const cs = getComputedStyle(s); const sp = document.createElement('span');
          sp.style.cssText = `position:absolute;visibility:hidden;white-space:pre;font:${cs.font};letter-spacing:${cs.letterSpacing}`;
          sp.textContent = s.options[s.selectedIndex].text; document.body.appendChild(sp); const tw = sp.getBoundingClientRect().width; sp.remove();
          return { t: sp.textContent, tw: Math.round(tw), place: Math.round(s.clientWidth - parseFloat(cs.paddingLeft) - parseFloat(cs.paddingRight)) }; }), VIS);
        verif(`saf · ${fmt} : chaque menu de la barre du dessin montre son choix EN ENTIER (« Contrainte », « Enveloppe »…)`,
          menus.length >= 2 && menus.every((m) => m.tw <= m.place + 0.5), JSON.stringify(menus));
        // (U8, lot 5 — revue du 15/11/2026 : « serre » remet la barre sur deux lignes et ses menus, élargis, passaient le
        //  contrôle ci-dessus ; à la tablette, la barre du centre tient sur UNE ligne : pas de « serre », tous ses enfants vus
        //  au même haut, à 1 px près)
        if (!tel) {
          const barre = await pg.evaluate((VIS) => { const b = document.querySelector('#stage .sf-barre');
            if (!b) return null;
            const hauts = [...b.children].filter((e) => e.checkVisibility(VIS)).map((e) => Math.round(e.getBoundingClientRect().top));
            return { serre: b.classList.contains('serre'), hauts }; }, VIS);
          verif(`saf · ${fmt} : U8 la barre du centre tient sur UNE ligne (carte, cas, k) — pas de « serre », ses menus au même haut`,
            !!barre && !barre.serre && barre.hauts.length >= 2 && Math.max(...barre.hauts) - Math.min(...barre.hauts) <= 1, JSON.stringify(barre));
        }
        const dv = await planS(pg);
        verif(`saf · ${fmt} : le plan est visible à sa taille (${tel ? '300 px de large au moins au téléphone' : '450 × 300 au moins'}), dans sa toile et dans l'écran ; la carte est sur la dalle ; chaque texte dans le dessin, aucun sur un autre`,
          !!dv && dv.dedans && dv.carteSurDalle && !dv.hors.length && !dv.dessus.length && (tel ? dv.l >= 300 : dv.l >= 450 && dv.h >= 300), JSON.stringify(dv ? { hors: dv.hors, dessus: dv.dessus, l: dv.l, h: dv.h, zone: dv.zone, dedans: dv.dedans, carte: dv.carteSurDalle, texte: dv.texte } : null).slice(0, 600));
        // ---- le châssis déplacé AU DOIGT : la page ne défile pas, l'étiquette suit, la position change
        const cdp = await cx.newCDPSession(pg);
        const doigt = (type, x, y) => cdp.send('Input.dispatchTouchEvent', { type, touchPoints: type === 'touchEnd' ? [] : [{ x: Math.round(x), y: Math.round(y) }] });
        const pxm = dv.dalle.l / 10;                                 // (la dalle fait 10,00 m de large)
        const [ax, ay] = centre(dv.appuis[0]);
        const gx = 0.60 * pxm, gy = 0.50 * pxm;                      // 0,60 m à droite, 0,50 m vers le haut
        const defile0 = await pg.evaluate(() => [scrollX, scrollY, (document.querySelector('.view.on .draw') || {}).scrollLeft || 0]);
        await doigt('touchStart', ax, ay);
        for (let k = 1; k <= 6; k++) { await doigt('touchMove', ax + gx * k / 6, ay - gy * k / 6); await pg.waitForTimeout(40); }
        const etiq = await pg.evaluate((VIS) => { const e = document.querySelector('#stage .sf-etiq'); return e && e.checkVisibility(VIS) ? e.textContent : null; }, VIS);
        await pg.screenshot({ path: path.join(OUT, `site_saf_${fmt}_doigt.png`) });
        await doigt('touchEnd');
        await calmeS(pg);
        const defile1 = await pg.evaluate(() => [scrollX, scrollY, (document.querySelector('.view.on .draw') || {}).scrollLeft || 0]);
        const dApres = await planS(pg);
        const [mx0, my0] = dansDalle(dv, 0, 10), [mx1, my1] = dansDalle(dApres, 0, 10);
        if (tel) { await pg.click('.mtabs [data-onglet="donnees"]'); await pg.waitForTimeout(200); }
        await ouvrirRubS(pg, 'grue');
        const ex = await lireChampS(pg, 'grue/ex'), ey = await lireChampS(pg, 'grue/ey');
        const tol = 0.05 + 2 / pxm;                                   // (le pas de 5 cm, et deux pixels du doigt)
        verif(`saf · ${fmt} : le châssis se déplace AU DOIGT — la page ne défile pas, l'étiquette suit le doigt (« ex = … ey = … »), et relâché le châssis est là où on l'a posé : e_x ≈ 0,60 m, e_y ≈ 0,50 m (au pas de 5 cm), la surface d'appui à cette place dans la dalle`,
          /^ex = [−\d,]+ m\s+ey = [−\d,]+ m$/.test(etiq || '') && JSON.stringify(defile0) === JSON.stringify(defile1) && Math.abs(ex - 0.60) <= tol && Math.abs(ey - 0.50) <= tol
          && Math.abs(Math.round(ex * 20) - ex * 20) < 1e-6 && Math.abs(mx1 - mx0 - ex) <= 3 / pxm && Math.abs(my1 - my0 + ey) <= 3 / pxm,
          JSON.stringify({ etiq, ex, ey, pose: [mx1 - mx0, my1 - my0], pxm, defile0, defile1 }));
        // ---- le résultat : le verdict, le tableau par k dans l'écran, le bouton d'export vu en entier
        if (tel) { await pg.click('.mtabs [data-onglet="resultat"]'); await pg.waitForTimeout(250); }
        const vr = await verdictS(pg);
        await tableKS(pg);
        const col = await pg.evaluate((VIS) => {
          const boite = (s) => { const e = [...document.querySelectorAll(s)].find((x) => x.checkVisibility(VIS)); if (!e) return null; const r = e.getBoundingClientRect(); return { g: Math.round(r.left), d: Math.round(r.right), l: Math.round(r.width), t: Math.round(r.height) }; };
          const cadre = boite('.panel.right') || { g: 0, d: innerWidth };
          const dedans = (b) => !!b && b.g >= cadre.g - 0.5 && b.d <= Math.min(cadre.d, innerWidth) + 0.5;
          const tk = boite('#resultat .sf-tk:not(.sf-tp)'), ex = boite('#resultat .sf-exp-b'), pr = boite('#resultat [data-suite]');
          return { tk, ex, pr, ok: dedans(tk) && dedans(ex) && dedans(pr), lignes: [...document.querySelectorAll('#resultat .sf-tk:not(.sf-tp) tbody tr')].filter((x) => x.checkVisibility(VIS)).length,
            els: [...document.querySelectorAll('#resultat .el.vc')].filter((x) => x.checkVisibility(VIS)).length };
        }, VIS);
        verif(`saf · ${fmt} : la colonne des vérifications — la carte SOL (σ max face à la limite), le tableau par k (cinq lignes), les lignes de contrôle, « Proposer » et le bouton d'export, tous DANS leur cadre`,
          !!vr && vr.dedans && /Contrainte de contact/.test(vr.texte) && col.ok && col.lignes === 5 && col.els >= 3, JSON.stringify({ vr: vr && vr.texte.slice(0, 80), col }));
        if (tel) await pg.screenshot({ path: path.join(OUT, `site_saf_${fmt}_resultat_haut.png`) });
        // ---- (lot 6) le CALCUL DES BANDES : la ligne « Flexion BX… » de la carte ARMATURES ouvre la fenêtre « bd-x » — la
        // section b × h du moteur Dalles (ses quatre vérifications) et le diagramme de couverture de M(s), VU à sa taille
        await pg.click('#resultat .el[data-calcul="bd-x"]');
        await pg.waitForTimeout(500);
        const bd = await pg.evaluate((VIS) => { const f = document.querySelector('#ck-bd-x');
          if (!f || !f.checkVisibility(VIS)) return null;
          const r = f.getBoundingClientRect(), s = f.querySelector('.sf-couv svg:last-of-type'), q = s && s.checkVisibility(VIS) ? s.getBoundingClientRect() : null;
          return { titre: (f.querySelector('.fl-h b') || {}).textContent || '', lignes: [...f.querySelectorAll('.vtab tbody tr')].filter((x) => x.checkVisibility(VIS)).length,
            dedans: r.left >= -0.5 && r.right <= innerWidth + 0.5, svg: q && { l: Math.round(q.width), h: Math.round(q.height) } }; }, VIS);
        await pg.screenshot({ path: path.join(OUT, `site_saf_${fmt}_bandes.png`) });
        verif(`saf · ${fmt} : le calcul des bandes — la ligne « Flexion » de la carte ARMATURES ouvre « Bandes BX… · section de calcul » (hauteur, deux faces, τ : quatre lignes par bande écrite — une pour deux bandes pareilles, deux sinon, comme ici où la grue a été déplacée) dans l'écran, et son diagramme de couverture est VU à sa taille (${tel ? '300' : '450'} px de large au moins)`,
          !!bd && /^Bandes BX1/.test(bd.titre) && bd.titre.endsWith('section de calcul') && bd.lignes >= 4 && bd.lignes % 4 === 0 && bd.dedans && !!bd.svg && bd.svg.l >= (tel ? 300 : 450) && bd.svg.h >= 100,
          JSON.stringify(bd));
        await pg.click('#ck-bd-x [data-fermer]');
        await pg.waitForTimeout(250);
      } catch (e) { verif(`saf · ${fmt} : le parcours va au bout`, false, String(e.message).split('\n')[0]); }
      verif(`saf · ${fmt} : aucune erreur JavaScript`, !pg.erreurs.length, pg.erreurs.join(' | ').slice(0, 300));
      await cx.close();
    }
  }

  // Le module « Rigidité du sol » (docs/sol/RIGIDITE_SOL_MOTEUR.md § 9) : le parcours de l'ingénieur qui tient un essai au
  // cône MÉCANIQUE (qc seul : le tableau du laboratoire). La fondation, la rubrique du sondage, le tableau COLLÉ (il part
  // dès le collage — on ne quitte pas la zone à la main), l'aperçu (un tableau : aucune valeur coupée, l'assise marquée),
  // « Remplir le tableau », les couches en LIGNES, une couche dépliée puis repliée, la fondation qui change (l'avis,
  // « Redécouper l'essai »), la fondation plus légère que les terres enlevées (l'avis, « Calculer en pression brute »).
  // À chaque pas le cadre Résultat dit ce que dit le TÉMOIN (le routeur rejoué en Python) ; et l'œil : rien ne déborde,
  // aucune valeur coupée, les gestes à 44 px au doigt. Aux trois formats, une capture de l'aperçu et des couches.
  // Puis l'essai À FROTTEMENT (§ 10) : collé, son aperçu range les couches sous le nom de leur sol (la classe de
  // Robertson), signale la tourbe, marque l'assise ; versé, chaque ligne porte ce nom ; la couche de tourbe dépliée
  // offre le geste des sols organiques. Enfin l'assise EN COTE (§ 11) : le tableau du laboratoire a donné la cote du
  // terrain ; « en cote », l'assise part de la cote qui garde la profondeur, et la profondeur suit quand la cote change.
  //   filtre « sol » ; « module:sol » le rejoue après le contrôle commun.
  if (!FILTRE || FILTRE === 'sol' || FILTRE === 'module:sol') {
    const cpO = require('child_process');
    const fsO = require('fs');
    const PYO = process.env.PYTHON || (fsO.existsSync('/usr/bin/python3.12') ? '/usr/bin/python3.12' : 'python3');
    await p.goto(`${BASE}/`);
    const PAGE_O = (await p.evaluate(async () => (await import('./js/modules.js')).MODULES)).sol.page;
    const racineO = path.join(__dirname, '..', '..');
    const VISO = { visibilityProperty: true, opacityProperty: true };
    // les pas, dans l'ordre : [le chemin, la valeur] — « @essai » : l'essai sans frottement de démonstration du module,
    // au format du classeur d'un laboratoire (profondeur, COTE, qc, effort total), que le témoin rend aussi
    const PAS_O = [['D', '2'], ['sondages/0/colle', '@essai'], ['sondages/0/import/valider', '1'], ['ouverte', '0/2'], ['ouverte', '0/2'],
      ['B', '0,6'], ['L', '0,6'], ['D', '7'], ['sondages/0/redecouper', '1'], ['sondages/0/import/valider', '1'], ['q', '10'], ['q_net', 'false']];
    const TEMOIN_O = [
      'import html, json, re, sys',
      'sys.path.insert(0, sys.argv[1])',
      'from api_web import routeur as R',
      'from api_web import sol as M',
      'def req(**k):',
      '    return json.loads(R.traiter(json.dumps(dict(module="sol", **k))))',
      'def nu(t):',
      '    return re.sub(r"\\s+", "", html.unescape(re.sub(r"<[^>]+>", "", t)))',
      'def lu(r):',
      '    s = r["etat"]["fondations"][0]["sondages"][0]',
      '    return {"resultat": nu(r["resultat"]), "message": r.get("message") or "", "couches": len(s["couches"]), "attente": s["import"] is not None,',
      '            "lignes": len(re.findall(r"<tr class=.sol-dq( sans)?.>", r["donnees"])), "avis": "ne résument plus" in r["donnees"],',
      '            "classes": len(re.findall(r"<tr class=.sol-dq-nat", r["donnees"])), "organique": "sol-organique" in r["donnees"],',
      '            "cotes": r["etat"]["fondations"][0].get("cotes"),',
      '            "brute": "sol-brute" in r["donnees"], "niveau": r["resume"].get("niveau")}',
      'essais = {"@essai": M._essai_qc_demo(laboratoire=True), "@tourbe": M._essai_fs_demo("tourbe")}',
      'r = req(action="nouveau")',
      'out = [lu(r)]',
      'for a, b in json.loads(sys.argv[2]):',
      '    r = req(action="modifier", etat=r["etat"], chemin=a.split("/"), valeur=essais.get(b, b))',
      '    assert r.get("ok"), (a, b, r.get("erreur"))',
      '    out.append(lu(r))',
      'print(json.dumps({"essai": essais["@essai"], "tourbe": essais["@tourbe"], "pas": out}))',
    ].join('\n');
    const fO = cpO.spawnSync(PYO, ['-c', TEMOIN_O, racineO, JSON.stringify(PAS_O)], { encoding: 'utf8', cwd: racineO, maxBuffer: 1 << 26 });
    let TO = null;
    try { TO = JSON.parse(fO.stdout.trim().split('\n').pop()); } catch (e) { TO = null; }
    verif('sol : le témoin (le routeur rejoué en Python) rend l\'essai de démonstration et ses treize états — l\'essai collé attend, le tableau rempli a ses couches, la fondation changée fait naître l\'avis, la fondation légère le geste « pression brute »',
      !!TO && TO.pas.length === PAS_O.length + 1 && TO.pas[2].attente && TO.pas[2].lignes >= 5 && !TO.pas[3].attente && TO.pas[3].couches >= 5 && TO.pas[8].avis && !TO.pas[3].avis
      && TO.pas[9].attente && !TO.pas[10].avis && TO.pas[11].brute && !TO.pas[12].brute && /Calculimpossible/.test(TO.pas[11].resultat) && /MN\/m³/.test(TO.pas[12].resultat),
      TO ? JSON.stringify(TO.pas.map((x) => [x.couches, x.attente, x.lignes, x.avis, x.brute, x.niveau])) : String(fO.stderr || '').slice(-300));
    // … et l'essai À FROTTEMENT de démonstration (1,4 m de tourbe sous 2 m de limon), sous la fondation de la note neuve
    const PAS_F = [['sondages/0/colle', '@tourbe'], ['sondages/0/import/valider', '1'], ['ouverte', '0/2'], ['sondages/0/couches/2/organique', '1']];
    const fF = cpO.spawnSync(PYO, ['-c', TEMOIN_O, racineO, JSON.stringify(PAS_F)], { encoding: 'utf8', cwd: racineO, maxBuffer: 1 << 26 });
    let TF = null;
    try { TF = JSON.parse(fF.stdout.trim().split('\n').pop()); } catch (e) { TF = null; }
    verif('sol : le témoin de l\'essai À FROTTEMENT — collé, il attend, ses couches rangées sous trois noms de sol ; versé, le résultat dit que le module vient de Robertson ; la tourbe dépliée offre le geste des sols organiques, qui s\'efface une fois fait',
      !!TF && TF.pas.length === PAS_F.length + 1 && TF.pas[1].attente && TF.pas[1].lignes >= 4 && TF.pas[1].classes === 3 && !TF.pas[2].attente && TF.pas[2].couches === TF.pas[1].lignes
      && /Moduletirédeqcetfs\(Robertson\)/.test(TF.pas[2].resultat) && TF.pas[3].organique && !TF.pas[4].organique && TF.pas[4].resultat !== TF.pas[3].resultat,
      TF ? JSON.stringify(TF.pas.map((x) => [x.couches, x.attente, x.lignes, x.classes, x.organique])) : String(fF.stderr || '').slice(-300));
    // … et l'assise EN COTE : le tableau du laboratoire versé sous une fondation assise à 2 m, puis « en cote », puis la cote à 50
    const PAS_C = [['D', '2'], ['sondages/0/colle', '@essai'], ['sondages/0/import/valider', '1'], ['cotes/mode', 'cote'], ['cotes/assise', '50']];
    const fC = cpO.spawnSync(PYO, ['-c', TEMOIN_O, racineO, JSON.stringify(PAS_C)], { encoding: 'utf8', cwd: racineO, maxBuffer: 1 << 26 });
    let TC = null;
    try { TC = JSON.parse(fC.stdout.trim().split('\n').pop()); } catch (e) { TC = null; }
    verif('sol : le témoin de l\'assise EN COTE — le tableau du laboratoire versé garde la cote de son terrain (52,40) ; « en cote », l\'assise part de 50,40 et le résultat ne change que de mots (la ligne du sondage dit sa profondeur : 2,00 m) ; à 50,00, il change (2,40 m)',
      !!TC && TC.pas.length === PAS_C.length + 1 && TC.pas[3].cotes && TC.pas[3].cotes.terrains['1'] === 52.4 && !TC.pas[3].cotes.actif && TC.pas[4].cotes.actif && TC.pas[4].cotes.assise === 50.4
      && TC.pas[4].resultat.includes('·assiseà2,00m') && TC.pas[4].resultat.replace('·assiseà2,00m', '') === TC.pas[3].resultat.replace('àD=2m', 'assiseàlacote50,40')
      && TC.pas[5].cotes.assise === 50 && TC.pas[5].resultat !== TC.pas[4].resultat && TC.pas[5].resultat.includes('·assiseà2,40m'),
      TC ? JSON.stringify(TC.pas.map((x) => x.cotes)) : String(fC.stderr || '').slice(-300));
    for (const [fmt, w, h, tel] of (TO && TF && TC ? [['pc', 1440, 900, false], ['tab1024', 1024, 768, false], ['iphone13', 390, 844, true]] : [])) {
      const cx = await b.newContext({ viewport: { width: w, height: h }, deviceScaleFactor: 2, isMobile: tel, hasTouch: tel || fmt === 'tab1024' });
      const pg = await cx.newPage();
      pg.erreurs = [];
      pg.on('pageerror', (e) => pg.erreurs.push(e.message));
      pg.on('console', (m) => { if (m.type() === 'error') pg.erreurs.push(m.text().slice(0, 300)); });
      const calmeO = async () => { await pg.waitForTimeout(120); await pg.waitForFunction(() => !document.querySelector('.calcule.on'), null, { timeout: 120000 }); await pg.waitForTimeout(160); };
      const rubO = async (k) => {
        if (tel) { await pg.click('.mtabs [data-onglet="donnees"]'); await pg.waitForTimeout(120); }
        if (!(await pg.$eval(`#donnees .sec[data-sec="${k}"]`, (x) => x.classList.contains('open')))) await pg.click(`#donnees .sec[data-sec="${k}"] > .sechd`);
        await pg.waitForTimeout(200);
      };
      const champO = async (chemin, valeur) => { const s = `#donnees input[data-chemin="${chemin}"]`; await pg.fill(s, String(valeur)); await pg.press(s, 'Enter'); await calmeO(); };
      const cliquerO = async (s) => { await pg.$eval(s, (x) => x.scrollIntoView({ block: 'center' })); await pg.click(s); await calmeO(); };
      // le cadre Résultat, comme le témoin le dit (la marque « Module à vérifier » est posée par la page, pas par le moteur)
      const resO = () => pg.evaluate(() => { const r = document.querySelector('#resultat'); if (!r) return ''; const c = r.cloneNode(true);
        c.querySelectorAll('.et-verif').forEach((x) => x.remove()); return c.textContent.replace(/\s+/g, ''); });
      const pareilO = async (i, T = TO) => { const lu = await resO(); const k = [...lu].findIndex((c, j) => c !== T.pas[i].resultat[j]);
        return lu === T.pas[i].resultat ? '' : `pas ${i} à ${k} : page « ${lu.slice(Math.max(0, k - 25), k + 40)} » · témoin « ${T.pas[i].resultat.slice(Math.max(0, k - 25), k + 40)} »`; };
      // ce que l'œil voit de la rubrique du sondage : l'essai en attente (son tableau, ses gestes), les couches, l'avis
      const voirO = () => pg.evaluate((VIS) => {
        const vis = (e) => !!e && e.checkVisibility(VIS);
        const bo = (e) => { const r = e.getBoundingClientRect(); return { g: r.left, d: r.right, h: r.top, b: r.bottom, l: r.width, t: r.height }; };
        const coupe = (e) => e.scrollWidth > e.clientWidth + 1;
        const zone = document.querySelector('#donnees textarea[data-chemin="sondages/0/colle"]');
        const carte = document.querySelector('#donnees .sol-attente');
        const table = carte && carte.querySelector('.sol-dqt');
        const panneau = document.querySelector('#donnees').getBoundingClientRect();
        const rangs = [...document.querySelectorAll('#donnees .sol-couches .sol-rang')].filter(vis);
        const ouverte = [...document.querySelectorAll('#donnees .sol-couche.on')].filter(vis);
        const champs = ouverte.length ? [...ouverte[0].querySelectorAll('input[data-chemin]')].filter(vis) : [];
        const marques = [...document.querySelectorAll('#donnees .sol-couches .sol-assise')].filter(vis);
        const avis = [...document.querySelectorAll('#donnees .msg')].filter(vis).map((m) => m.textContent.replace(/\s+/g, ' ').trim());
        return { deborde: document.documentElement.scrollWidth > innerWidth, zoneVue: vis(zone), zoneActive: document.activeElement === zone, zoneTexte: zone ? zone.value.length : -1,
          attente: vis(carte), titre: carte ? (carte.querySelector('.sh2') || { textContent: '' }).textContent.replace(/\s+/g, ' ').trim() : '',
          lignes: table ? table.querySelectorAll('tr.sol-dq').length : 0, entetes: table ? [...table.querySelectorAll('th')].map((t) => t.textContent.replace(/\s+/g, ' ').trim()) : [],
          cellulesCoupees: table ? [...table.querySelectorAll('th, td')].filter(coupe).map((c) => c.textContent.trim()) : [],
          tableDedans: !!table && bo(table).g >= bo(carte).g - 1 && bo(table).d <= bo(carte).d + 1 && bo(carte).d <= panneau.right + 1,
          assiseApercu: carte ? [...carte.querySelectorAll('.sol-assise')].filter(vis).map((m) => m.textContent.trim()) : [],
          gestes: carte ? [...carte.querySelectorAll('button[data-chemin]')].filter(vis).map((x) => ({ t: x.textContent.trim(), h: Math.round(bo(x).t), dedans: bo(x).d <= panneau.right + 1 })) : [],
          ecart: carte ? ([...carte.querySelectorAll('.hint, .aide, .msg')].map((x) => x.textContent.replace(/\s+/g, ' ').trim()).find((t) => /mesure par mesure/.test(t)) || '') : '',
          rangs: rangs.length, rangsBas: rangs.map((r) => Math.round(bo(r).t)), resumesCoupes: rangs.map((r) => r.querySelector('.sol-rs')).filter((x) => x && coupe(x)).map((x) => x.textContent.trim()),
          rangsDedans: rangs.every((r) => bo(r).g >= panneau.left - 1 && bo(r).d <= panneau.right + 1), marques: marques.map((m) => m.textContent.trim()),
          ouvertes: ouverte.length, champs: champs.map((c) => c.dataset.chemin.split('/').pop()), champsCoupes: champs.filter(coupe).map((c) => `${c.dataset.chemin} « ${c.value} »`),
          ouverteDedans: ouverte.length ? bo(ouverte[0]).g >= panneau.left - 1 && bo(ouverte[0]).d <= panneau.right + 1 : null,
          prudent: !!document.querySelector('#donnees .sol-prudent'), legende: ouverte.length ? (ouverte[0].querySelector('.sol-leg') || { textContent: '' }).textContent.replace(/\s+/g, ' ').trim() : '',
          avis, redecouper: [...document.querySelectorAll('#donnees button[data-chemin="sondages/0/redecouper"]')].filter(vis).map((x) => Math.round(bo(x).t)),
          brute: [...document.querySelectorAll('#donnees .sol-brute')].filter(vis).map((x) => ({ t: x.textContent.trim(), h: Math.round(bo(x).t), dedans: bo(x).d <= panneau.right + 1 })) };
      }, VISO);
      try {
        await pretEcran(pg, { apres: await ouvrir(pg, `${BASE}/${PAGE_O}?${new URLSearchParams({ nom: 'Essai au cône', chantier: 'Contrôle sol' })}`) });
        await calmeO();
        // ---- 0. le menu « Méthode » : un menu natif coupe son texte sans rien dire — chaque libellé est mesuré (à la police
        //         du menu) contre la place qu'il lui laisse (vu le 03/12/2026 : « Sol en couches · essai ou s… »)
        const menu = await pg.evaluate((VIS) => { const sel = document.querySelector('#donnees select[data-chemin="mode"]');
          if (!sel || !sel.checkVisibility(VIS)) return null;
          const cs = getComputedStyle(sel), cv = document.createElement('canvas').getContext('2d');
          cv.font = `${cs.fontStyle} ${cs.fontWeight} ${cs.fontSize} ${cs.fontFamily}`;
          const place = sel.clientWidth - parseFloat(cs.paddingLeft) - parseFloat(cs.paddingRight);
          return { place: Math.round(place), choisi: sel.options[sel.selectedIndex].textContent, options: [...sel.options].map((o) => ({ t: o.textContent, l: Math.ceil(cv.measureText(o.textContent).width) })) }; }, VISO);
        verif(`sol · ${fmt} : le menu « Méthode » — cinq choix, le calcul sur le terrain d'abord puis quatre « Outil · … », et AUCUN libellé plus large que la place que le menu lui laisse (il serait coupé sans rien dire)`,
          !!menu && menu.options.length === 5 && /couches/.test(menu.options[0].t) && menu.options.slice(1).every((o) => /^Outil · /.test(o.t)) && menu.options.every((o) => o.l <= menu.place),
          JSON.stringify(menu));
        // ---- 1. la fondation (assise à 2 m, sous le préforage), puis la rubrique du sondage
        await champO('D', '2');
        await rubO('s1');
        const v1 = await voirO();
        verif(`sol · ${fmt} : la rubrique du sondage — la zone « Coller l'essai » se voit, vide ; les trois couches de la note neuve sont des LIGNES (aucune dépliée), chacune dans la colonne, son résumé lisible en entier ; l'ASSISE (2 m) est marquée une fois ; pas de bouton « Redécouper » sans essai`,
          v1.zoneVue && v1.zoneTexte === 0 && !v1.attente && v1.rangs === 3 && v1.ouvertes === 0 && v1.rangsDedans && !v1.resumesCoupes.length && v1.marques.length === 1
          && /2,00 m/i.test(v1.marques[0]) && !v1.redecouper.length && !v1.deborde && (!tel || v1.rangsBas.every((x) => x >= 44)) && !(await pareilO(1)), JSON.stringify(v1).slice(0, 500) + (await pareilO(1)));
        // ---- 2. le tableau du laboratoire COLLÉ : il part aussitôt (rien d'autre n'est touché)
        await pg.evaluate((txt) => { const z = document.querySelector('#donnees textarea[data-chemin="sondages/0/colle"]'); z.focus(); z.value = txt; const dt = new DataTransfer();
          dt.setData('text/plain', txt); z.dispatchEvent(new ClipboardEvent('paste', { clipboardData: dt, bubbles: true, cancelable: true })); }, TO.essai);
        const parti = await pg.waitForSelector('#donnees .sol-attente', { timeout: 30000 }).then(() => true, () => false);
        await calmeO();
        const v2 = await voirO();
        verif(`sol · ${fmt} : le tableau du laboratoire COLLÉ part dès le collage (la zone est quittée pour nous : rien d'autre n'a été touché) — l'essai attend, dit son nombre de points UNE fois, et son aperçu est un TABLEAU (profondeur, qc, M) de ${TO.pas[2].lignes} lignes, comme le témoin, sans une cellule coupée, dans sa carte ; l'assise y est marquée ; ce que les couches gardent d'écart avec le calcul mesure par mesure est dit`,
          parti && v2.attente && !v2.zoneActive && v2.lignes === TO.pas[2].lignes && v2.entetes.length === 3 && /profondeur/.test(v2.entetes[0]) && !v2.cellulesCoupees.length && v2.tableDedans
          && v2.assiseApercu.length === 1 && /2,00 m/i.test(v2.assiseApercu[0]) && (v2.titre.match(/points/g) || []).length === 1 && /mesure par mesure/.test(v2.ecart) && !v2.deborde && !(await pareilO(2)),
          JSON.stringify({ parti, ...v2 }).slice(0, 700) + (await pareilO(2)));
        verif(`sol · ${fmt} : « Remplir le tableau » et « Abandonner » se voient, dans la colonne${tel || fmt === 'tab1024' ? ', à 44 px au doigt' : ''}`,
          v2.gestes.length === 2 && /Remplir le tableau/.test(v2.gestes[0].t) && /Abandonner/.test(v2.gestes[1].t) && v2.gestes.every((x) => x.dedans && (!(tel || fmt === 'tab1024') || x.h >= 44)), JSON.stringify(v2.gestes));
        await pg.$eval('#donnees .sol-attente', (x) => x.scrollIntoView({ block: 'start' }));
        await pg.waitForTimeout(200);
        await pg.screenshot({ path: path.join(OUT, `site_sol_apercu_${fmt}.png`) });
        // ---- 3. « Remplir le tableau » : les couches, en lignes
        await cliquerO('#donnees .sol-attente button[data-chemin="sondages/0/import/valider"]');
        const v3 = await voirO();
        verif(`sol · ${fmt} : « Remplir le tableau » — ${TO.pas[3].couches} couches, comme le témoin, chacune une LIGNE dans la colonne, son résumé (qc, M bas–haut) lu en entier ; l'assise marquée une fois ; l'essai n'attend plus et « Redécouper l'essai » existe ; le cadre Résultat dit ce que dit le témoin (k encadré, M = 1,5 à 2,25 × qc, où se fait le tassement)`,
          !v3.attente && v3.rangs === TO.pas[3].couches && v3.rangsDedans && !v3.resumesCoupes.length && v3.marques.length === 1 && v3.redecouper.length === 1 && !v3.deborde
          && /Moduletirédelapointe/.test(TO.pas[3].resultat) && /Oùsefaitletassement/.test(TO.pas[3].resultat) && !(await pareilO(3)), JSON.stringify(v3).slice(0, 500) + (await pareilO(3)));
        await pg.$eval('#donnees .sol-couches', (x) => x.scrollIntoView({ block: 'start' }));
        await pg.waitForTimeout(200);
        await pg.screenshot({ path: path.join(OUT, `site_sol_couches_${fmt}.png`) });
        // ---- 4. une couche dépliée, puis repliée
        await cliquerO('#donnees .sol-rang[data-valeur="0/2"]');
        const v4 = await voirO();
        verif(`sol · ${fmt} : un clic sur une ligne la déplie SEULE — ses champs (épaisseur, pointe, module, module haut, poids ; pas de frottement : l'essai n'en a pas), chaque valeur lue en entier, la carte dans la colonne ; elle dit « M = 1,5 × qc » sans proposer le geste « Prudent » (elle l'est déjà)`,
          v4.ouvertes === 1 && v4.rangs === TO.pas[3].couches - 1 && ['h', 'qc', 'M', 'M_haut', 'gamma'].every((k) => v4.champs.includes(k)) && !v4.champs.includes('rf') && !v4.champsCoupes.length
          && v4.ouverteDedans && !v4.prudent && /M = 1,5 × q\s?c/.test(v4.legende) && !v4.deborde && !(await pareilO(4)), JSON.stringify(v4).slice(0, 500) + (await pareilO(4)));
        await cliquerO('#donnees .sol-couche.on .sol-replier');
        const v5 = await voirO();
        verif(`sol · ${fmt} : le chevron de la couche dépliée la replie`, v5.ouvertes === 0 && v5.rangs === TO.pas[3].couches && !(await pareilO(5)), JSON.stringify({ o: v5.ouvertes, r: v5.rangs }));
        // ---- 5. la fondation CHANGE (une semelle de 0,6 m, à 7 m) : le découpage ne tient plus, l'écran le dit
        await rubO('fo');
        await champO('B', '0,6'); await champO('L', '0,6'); await champO('D', '7');
        await rubO('s1');
        const v8 = await voirO();
        verif(`sol · ${fmt} : la fondation change après le découpage — l'avis « Ces couches ne résument plus l'essai pour cette fondation » se voit, avec son écart, et le geste « Redécouper l'essai »${tel ? ' (44 px)' : ''} ; le témoin le dit aussi`,
          TO.pas[8].avis && v8.avis.some((t) => /ne résument plus l'essai pour cette fondation : k y sort \d+ % trop (grand|petit)/.test(t)) && v8.redecouper.length === 2 && (!tel || v8.redecouper.every((x) => x >= 44))
          && !v8.deborde && !(await pareilO(8)), JSON.stringify({ avis: v8.avis, r: v8.redecouper }).slice(0, 500) + (await pareilO(8)));
        await cliquerO('#donnees .msg ~ .sol-actions button[data-chemin="sondages/0/redecouper"]');
        const v9 = await voirO();
        verif(`sol · ${fmt} : « Redécouper l'essai » rouvre l'aperçu sur les mesures GARDÉES (rien à recoller) — l'essai attend, son tableau a ${TO.pas[9].lignes} lignes comme le témoin, l'assise à 7 m y est marquée`,
          v9.attente && v9.lignes === TO.pas[9].lignes && v9.zoneTexte === 0 && v9.assiseApercu.length === 1 && /7,00 m/i.test(v9.assiseApercu[0]) && !v9.cellulesCoupees.length && !(await pareilO(9)),
          JSON.stringify(v9).slice(0, 400) + (await pareilO(9)));
        await cliquerO('#donnees .sol-attente button[data-chemin="sondages/0/import/valider"]');
        const v10 = await voirO();
        verif(`sol · ${fmt} : … « Remplir le tableau » redécoupe pour la fondation du moment : ${TO.pas[10].couches} couches comme le témoin, et l'avis a disparu`,
          !v10.attente && v10.rangs === TO.pas[10].couches && !v10.avis.some((t) => /ne résument plus/.test(t)) && !(await pareilO(10)), JSON.stringify({ r: v10.rangs, avis: v10.avis }) + (await pareilO(10)));
        // ---- 6. la fondation plus légère que les terres enlevées
        await rubO('fo');
        await champO('q', '10');
        const v11 = await voirO();
        verif(`sol · ${fmt} : une fondation plus légère que les terres enlevées (q = 10 kPa à 7 m) — le résultat dit « Calcul impossible », et la rubrique « Fondation » dit pourquoi, avec le geste « Calculer en pression brute »${tel ? ' (44 px)' : ''}, dans la colonne`,
          v11.avis.some((t) => /La fondation pèse moins que les terres enlevées : q = 10 kPa pour \d+ kPa/.test(t)) && v11.brute.length === 1 && /Calculer en pression brute/.test(v11.brute[0].t) && v11.brute[0].dedans
          && (!tel || v11.brute[0].h >= 44) && !v11.deborde && !(await pareilO(11)), JSON.stringify({ avis: v11.avis, b: v11.brute }).slice(0, 400) + (await pareilO(11)));
        await cliquerO('#donnees .sol-brute');
        const v12 = await voirO();
        verif(`sol · ${fmt} : … ce geste rend un k (en pression brute) et l'avis disparaît ; le cadre Résultat dit ce que dit le témoin`,
          !v12.brute.length && !v12.avis.some((t) => /pèse moins/.test(t)) && /MN\/m³/.test(await resO()) && !(await pareilO(12)), JSON.stringify({ b: v12.brute, avis: v12.avis }) + (await pareilO(12)));
        // ---- 7. l'essai À FROTTEMENT, dans une note neuve (semelle de 2 m assise à 1 m) : la tourbe sous le limon
        //         ce que l'œil voit de plus : les noms de sol (une ligne chacun, celui de la tourbe en couleur d'avis), le
        //         geste des sols organiques
        const voirF = () => pg.evaluate((VIS) => {
          const vis = (e) => !!e && e.checkVisibility(VIS);
          const bo = (e) => { const r = e.getBoundingClientRect(); return { g: r.left, d: r.right, t: r.height }; };
          const panneau = document.querySelector('#donnees').getBoundingClientRect();
          const carte = document.querySelector('#donnees .sol-attente');
          const noms = carte ? [...carte.querySelectorAll('tr.sol-dq-nat')].filter(vis) : [];
          const geste = [...document.querySelectorAll('#donnees .sol-organique')].filter(vis);
          const reglages = carte ? ['seuil', 'h_min', 'nappe'].map((k) => carte.querySelector(`[data-chemin="sondages/0/import/${k}"]`)).filter(vis).length : 0;
          return { noms: noms.map((n) => n.textContent.replace(/\s+/g, ' ').trim()), org: noms.filter((n) => n.classList.contains('org')).map((n) => getComputedStyle(n.querySelector('td')).color),
            encre: noms.filter((n) => !n.classList.contains('org')).map((n) => getComputedStyle(n.querySelector('td')).color),
            nomsDedans: noms.every((n) => bo(n).g >= bo(carte).g - 1 && bo(n).d <= bo(carte).d + 1), reglages,
            rapports: !!document.querySelector('#donnees [data-chemin="qc_seul/a_bas"]'),
            geste: geste.map((x) => ({ t: x.textContent.replace(/\s+/g, ' ').trim(), h: Math.round(bo(x).t), dedans: bo(x).g >= panneau.left - 1 && bo(x).d <= panneau.right + 1, coupe: x.scrollWidth > x.clientWidth + 1 })),
            resumes: [...document.querySelectorAll('#donnees .sol-couches .sol-rang .sol-rs')].filter(vis).map((x) => x.textContent.replace(/\s+/g, ' ').trim()) };
        }, VISO);
        await pretEcran(pg, { apres: await ouvrir(pg, `${BASE}/${PAGE_O}?${new URLSearchParams({ nom: 'Essai au piézocône', chantier: 'Contrôle sol' })}`) });
        await calmeO();
        await rubO('s1');
        await pg.evaluate((txt) => { const z = document.querySelector('#donnees textarea[data-chemin="sondages/0/colle"]'); z.focus(); z.value = txt; const dt = new DataTransfer();
          dt.setData('text/plain', txt); z.dispatchEvent(new ClipboardEvent('paste', { clipboardData: dt, bubbles: true, cancelable: true })); }, TF.tourbe);
        const partiF = await pg.waitForSelector('#donnees .sol-attente', { timeout: 30000 }).then(() => true, () => false);
        await calmeO();
        const f1 = await voirO();
        const g1 = await voirF();
        verif(`sol · ${fmt} : un essai À FROTTEMENT collé — son aperçu garde les trois réglages de l'écran (nappe, finesse, épaisseur minimale), pas les rapports M / qc ; le même TABLEAU (profondeur, qc, M) de ${TF.pas[1].lignes} lignes comme le témoin, sans une cellule coupée, dans sa carte ; ses couches rangées sous ${TF.pas[1].classes} noms de sol, celui de la tourbe d'une AUTRE couleur ; l'assise (1 m) marquée ; l'écart avec le calcul mesure par mesure est dit`,
          partiF && f1.attente && f1.lignes === TF.pas[1].lignes && f1.entetes.length === 3 && !f1.cellulesCoupees.length && f1.tableDedans && g1.reglages === 3 && !g1.rapports
          && g1.noms.length === TF.pas[1].classes && g1.nomsDedans && g1.noms.some((t) => /Sol organique, tourbe/.test(t)) && g1.org.length === 1 && g1.encre.length === 2 && !g1.encre.includes(g1.org[0])
          && f1.assiseApercu.length === 1 && /1,00 m/i.test(f1.assiseApercu[0]) && /mesure par mesure/.test(f1.ecart) && !f1.deborde && !(await pareilO(1, TF)),
          JSON.stringify({ partiF, l: f1.lignes, e: f1.entetes, c: f1.cellulesCoupees, ...g1, a: f1.assiseApercu, ec: f1.ecart }).slice(0, 700) + (await pareilO(1, TF)));
        verif(`sol · ${fmt} : … l'avis « Sol organique d'après Robertson » se voit, avec ses deux chiffres (ce que rend la corrélation, ce que prennent les rapports de sondage)`,
          f1.avis.some((t) => /Sol organique d'après Robertson \(I\s?c ≥ 3,6\) de 2,00 à 3,40 m : la corrélation y donne M = [\d,]+ à [\d,]+ × q\s?c\s?, quand les rapports de sondage prennent 0,5 à 0,7 × q\s?c/.test(t)),
          JSON.stringify(f1.avis).slice(0, 500));
        await pg.$eval('#donnees .sol-attente', (x) => x.scrollIntoView({ block: 'start' }));
        await pg.waitForTimeout(200);
        await pg.screenshot({ path: path.join(OUT, `site_sol_frottement_apercu_${fmt}.png`) });
        await cliquerO('#donnees .sol-attente button[data-chemin="sondages/0/import/valider"]');
        const f2 = await voirO();
        const g2 = await voirF();
        verif(`sol · ${fmt} : « Remplir le tableau » — ${TF.pas[2].couches} couches comme le témoin, chacune une LIGNE dans la colonne qui porte le NOM de son sol, lue en entier ; l'assise marquée une fois ; le cadre Résultat dit ce que dit le témoin : le module vient de Robertson, et son rapport à qc est mis en face de celui des rapports de sondage`,
          !f2.attente && f2.rangs === TF.pas[2].couches && f2.rangsDedans && !f2.resumesCoupes.length && f2.marques.length === 1 && g2.resumes.length === TF.pas[2].couches
          && g2.resumes.filter((t) => /^Sol organique, tourbe · q\s?c/.test(t)).length === 2 && g2.resumes.every((t) => /^[A-ZS][^·]+ · q\s?c [\d,]+ · M [\d,]+–[\d,]+ MPa$/.test(t))
          && /Lesrapportsdesondagebelgesprennent1,5à2,5×qc/.test(TF.pas[2].resultat) && !f2.deborde && !(await pareilO(2, TF)), JSON.stringify({ r: f2.rangs, s: g2.resumes, c: f2.resumesCoupes }).slice(0, 600) + (await pareilO(2, TF)));
        await pg.$eval('#donnees .sol-couches', (x) => x.scrollIntoView({ block: 'start' }));
        await pg.waitForTimeout(200);
        await pg.screenshot({ path: path.join(OUT, `site_sol_frottement_couches_${fmt}.png`) });
        await cliquerO('#donnees .sol-rang[data-valeur="0/2"]');
        const f3 = await voirO();
        const g3 = await voirF();
        verif(`sol · ${fmt} : la couche de tourbe dépliée — ses champs, frottement compris (l'essai en a un), chaque valeur lue en entier ; sa légende dit « sol organique d'après Robertson » ; le geste offert est « Organique : M = 0,5 à 0,7 × qc »${tel ? ' (44 px)' : ''}, dans la colonne, lu en entier — pas « Prudent : 1,5 × qc »`,
          f3.ouvertes === 1 && ['h', 'qc', 'M', 'M_haut', 'gamma', 'rf'].every((k) => f3.champs.includes(k)) && !f3.champsCoupes.length && f3.ouverteDedans && !/Prudent/.test(JSON.stringify(g3.geste))
          && /sol organique d'après Robertson/.test(f3.legende) && g3.geste.length === 1 && /^Organique : M = 0,5 à 0,7 × q\s?c = [\d,]+ à [\d,]+ MPa$/.test(g3.geste[0].t) && g3.geste[0].dedans && !g3.geste[0].coupe
          && (!tel || g3.geste[0].h >= 44) && !f3.deborde && !(await pareilO(3, TF)), JSON.stringify({ o: f3.ouvertes, ch: f3.champs, l: f3.legende, g: g3.geste }).slice(0, 600) + (await pareilO(3, TF)));
        await cliquerO('#donnees .sol-organique');
        const g4 = await voirF();
        verif(`sol · ${fmt} : … ce geste fait, le bouton s'efface et le cadre Résultat dit ce que dit le témoin (k a baissé)`,
          !g4.geste.length && !(await pareilO(4, TF)) && TF.pas[4].resultat !== TF.pas[3].resultat, JSON.stringify(g4.geste) + (await pareilO(4, TF)));
        // ---- 8. l'assise EN COTE, dans une note neuve : le tableau du laboratoire (terrain à la cote 52,40) versé sous une
        //         fondation assise à 2 m ; ce que l'œil voit de la rubrique « Fondation » : le choix, les cotes, où l'assise tombe
        const voirC = () => pg.evaluate((VIS) => {
          const vis = (e) => !!e && e.checkVisibility(VIS);
          const bo = (e) => { const r = e.getBoundingClientRect(); return { g: r.left, d: r.right, t: r.height }; };
          const panneau = document.querySelector('#donnees').getBoundingClientRect();
          const dedans = (e) => bo(e).g >= panneau.left - 1 && bo(e).d <= panneau.right + 1;
          const champ = (c) => { const x = document.querySelector(`#donnees input[data-chemin="${c}"]`); return vis(x) ? x : null; };
          const seg = [...document.querySelectorAll('#donnees button[data-chemin="cotes/mode"]')].filter(vis);
          const terrains = [...document.querySelectorAll('#donnees input[data-chemin^="cotes/terrains/"]')].filter(vis);
          const cotes = [champ('cotes/assise'), ...terrains].filter(Boolean);
          return { D: champ('D') ? champ('D').value : null, assise: champ('cotes/assise') ? champ('cotes/assise').value : null, terrains: terrains.map((x) => x.value),
            coupes: cotes.filter((x) => x.scrollWidth > x.clientWidth + 1).map((x) => `${x.dataset.chemin} « ${x.value} »`), champsDedans: cotes.every(dedans),
            seg: seg.map((x) => ({ t: x.textContent.trim(), on: x.classList.contains('on'), h: Math.round(bo(x).t), dedans: dedans(x) })),
            dits: [...document.querySelectorAll('#donnees .sol-cote')].filter(vis).map((x) => ({ t: x.textContent.replace(/\s+/g, ' ').trim(), dedans: dedans(x) })),
            marques: [...document.querySelectorAll('#donnees .sol-couches .sol-assise')].filter(vis).map((m) => m.textContent.trim()),
            deborde: document.documentElement.scrollWidth > innerWidth };
        }, VISO);
        await pretEcran(pg, { apres: await ouvrir(pg, `${BASE}/${PAGE_O}?${new URLSearchParams({ nom: 'Dalle à la cote', chantier: 'Contrôle sol' })}`) });
        await calmeO();
        await rubO('fo');          // (la note neuve s'ouvre sur la rubrique laissée ouverte dans la précédente : le sondage)
        await champO('D', '2');
        await rubO('s1');
        await pg.evaluate((txt) => { const z = document.querySelector('#donnees textarea[data-chemin="sondages/0/colle"]'); z.focus(); z.value = txt; const dt = new DataTransfer();
          dt.setData('text/plain', txt); z.dispatchEvent(new ClipboardEvent('paste', { clipboardData: dt, bubbles: true, cancelable: true })); }, TC.essai);
        await pg.waitForSelector('#donnees .sol-attente', { timeout: 30000 });
        await calmeO();
        await cliquerO('#donnees .sol-attente button[data-chemin="sondages/0/import/valider"]');
        await rubO('fo');
        const c0 = await voirC();
        verif(`sol · ${fmt} : la rubrique « Fondation » offre l'assise « sous le terrain » (retenu) ou « en cote », deux segments dans la colonne${tel ? ' (44 px)' : ''} ; le champ D y est, pas de cote`,
          c0.seg.length === 2 && /sous le terrain/.test(c0.seg[0].t) && c0.seg[0].on && /en cote/.test(c0.seg[1].t) && !c0.seg[1].on && c0.seg.every((x) => x.dedans && (!tel || x.h >= 44))
          && c0.D === '2' && c0.assise === null && !c0.terrains.length && !c0.deborde && !(await pareilO(3, TC)), JSON.stringify(c0) + (await pareilO(3, TC)));
        await cliquerO('#donnees button[data-chemin="cotes/mode"][data-valeur="cote"]');
        const c1 = await voirC();
        verif(`sol · ${fmt} : « en cote » — la cote de l'assise part de 50,4 (le terrain du laboratoire, 52,4, moins les 2 m saisis) : les deux se lisent en entier, dans la colonne ; sous le terrain, « assise à 2,00 m sous ce terrain » ; le champ D a laissé la place ; le cadre Résultat dit ce que dit le témoin (le même k, « assise à la cote 50,40 »)`,
          c1.seg[1].on && !c1.seg[0].on && c1.D === null && c1.assise === '50,4' && c1.terrains.length === 1 && c1.terrains[0] === '52,4' && !c1.coupes.length && c1.champsDedans
          && c1.dits.length === 1 && /^assise à 2,00 m sous ce terrain$/.test(c1.dits[0].t) && c1.dits[0].dedans && !c1.deborde && !(await pareilO(4, TC)), JSON.stringify(c1) + (await pareilO(4, TC)));
        await champO('cotes/assise', '50');
        const c2 = await voirC();
        verif(`sol · ${fmt} : la cote de l'assise passe à 50 — « assise à 2,40 m sous ce terrain », et le cadre Résultat dit ce que dit le témoin (k a changé)`,
          c2.assise === '50' && c2.dits.length === 1 && /^assise à 2,40 m sous ce terrain$/.test(c2.dits[0].t) && !c2.deborde && !(await pareilO(5, TC)), JSON.stringify(c2) + (await pareilO(5, TC)));
        await pg.$eval('#donnees .sec[data-sec="fo"]', (x) => x.scrollIntoView({ block: 'start' }));
        await pg.waitForTimeout(200);
        await pg.screenshot({ path: path.join(OUT, `site_sol_cote_${fmt}.png`) });
        await rubO('s1');
        const c3 = await voirC();
        verif(`sol · ${fmt} : … dans la rubrique du sondage, l'assise est marquée à SA profondeur (2,40 m)`,
          c3.marques.length === 1 && /2,40 m/i.test(c3.marques[0]), JSON.stringify(c3.marques));
      } catch (e) { verif(`sol · ${fmt} : le parcours va au bout`, false, String(e.message).split('\n')[0]); }
      verif(`sol · ${fmt} : aucune erreur JavaScript`, !pg.erreurs.length, pg.erreurs.join(' | ').slice(0, 300));
      await cx.close();
    }
  }

  // Le module « Prix des grues » (docs/site/PRIX_GRUES.md) : la base des prix n'est pas dans la note — c'est le CARNET du
  // module, gardé dans ce navigateur. Le parcours importe la BASE DE TEST (prix fictifs, loueurs A/B/C) par le champ du
  // fichier, joue le test T1 du cahier comme un utilisateur (catalogue, grue, dates, HSC, deux prix forcés tapés DANS le
  // tableau et leur justification) et MESURE ce que l'œil voit : le total de T1 (son attendu dans la base de test, des
  // montants fictifs) lu dans la colonne du résultat (visible, dans l'écran), le tableau du détail à sa place, la ligne
  // forcée en orange. Puis la page « Fondations » : valider l'ancien retour de la case de T1 change le total du calcul ; la page « Base des prix » : le tableau du catalogue. Aux
  // trois formats : rien ne déborde de la page, le total se lit (au téléphone, dans l'onglet Résultat), chaque poste du
  // détail est une carte lisible au téléphone ; « Note PDF » rend le rapport de la grue (un PDF qui dit le total).
  //   filtre « prix_grues » ; « module:prix_grues » le rejoue après le contrôle commun.
  if (!FILTRE || FILTRE === 'prix_grues' || FILTRE === 'module:prix_grues') {
    const fsP = require('fs');
    await p.goto(`${BASE}/`);
    const MODS_P = await p.evaluate(async () => (await import('./js/modules.js')).MODULES);
    const PAGE_P = MODS_P.prix_grues.page;
    const BASE_TEST = path.join(__dirname, '..', '..', 'tests', 'donnees', 'prix_grues_base_test.json');
    const VIS = { visibilityProperty: true, opacityProperty: true };
    const T1 = JSON.parse(fsP.readFileSync(BASE_TEST, 'utf8')).tests_acceptation[0];
    const FINE = ' ', NBSP = ' ';
    const eur = (n) => `${String(n).replace(/\B(?=(\d{3})+(?!\d))/g, FINE)}${NBSP}€`;
    const calmeP = async (pg) => {
      await pg.waitForTimeout(150);
      await pg.waitForFunction(() => document.body.dataset.ecran === 'pret' && !document.querySelector('.bench.occupe, body.occupe'), null, { timeout: 30000 }).catch(() => {});
      await pg.waitForTimeout(250);
    };
    const ouvrirRub = async (pg, cle) => {
      const ouverte = await pg.evaluate((k) => { const s = document.querySelector(`#donnees .sec[data-sec="${k}"]`); return !s || s.classList.contains('open'); }, cle);
      if (!ouverte) { await pg.click(`#donnees .sec[data-sec="${cle}"] .sechd`); await pg.waitForTimeout(150); }
    };
    const onglet = async (pg, t, tel) => { if (tel) { await pg.click(`.mtabs [data-onglet="${t}"]`); await pg.waitForTimeout(250); } };
    const taper = async (pg, sel, v) => { const el = pg.locator(sel).first(); await el.scrollIntoViewIfNeeded(); await el.click(); await el.fill(v); await el.press('Tab'); await calmeP(pg); };
    // le total que l'œil lit : le texte de .pg-total, s'il est VISIBLE et dans l'écran
    const totalVu = (pg) => pg.evaluate((VIS) => {
      const t = document.querySelector('#resultat .pg-total');
      if (!t || !t.checkVisibility(VIS)) return null;
      t.scrollIntoView({ block: 'nearest' });
      const r = t.getBoundingClientRect();
      return { texte: t.textContent.replace(/\s+HTVA.*$/, '').trim(), dedans: r.left >= -0.5 && r.right <= innerWidth + 0.5 && r.width > 40 && r.height > 18 };
    }, VIS);
    const deborde = (pg) => pg.evaluate(() => document.documentElement.scrollWidth > innerWidth + 1);
    for (const [fmt, vp, tel] of [['pc', { width: 1440, height: 900 }, false], ['tablette', { width: 1024, height: 768 }, false], ['telephone', { width: 390, height: 844 }, true]]) {
      const c = await b.newContext({ viewport: vp, acceptDownloads: true, ...(tel ? { hasTouch: true, isMobile: true } : {}) });
      const g = await c.newPage();
      const erreurs = [];
      g.on('pageerror', (e) => erreurs.push(e.message));
      try {
        await pretEcran(g, { apres: await ouvrir(g, `${BASE}/${PAGE_P}?${new URLSearchParams({ nom: 'Projet essai', chantier: 'Chantier essai' })}`) });
        await calmeP(g);
        const vide = await g.evaluate((VIS) => { const l = document.querySelector('#stage .pg-vide label[for="pg-import-base"]');
          return !!document.querySelector('#pg-import-base[data-chemin="base/importer"]') && !!l; }, VIS);
        await g.setInputFiles('#pg-import-base', BASE_TEST);
        await calmeP(g);
        await g.waitForFunction(() => !!document.querySelector('#donnees select[data-chemin="g/cas"]'), null, { timeout: 30000 }).catch(() => {});
        await ouvrirRub(g, 'grue');
        await g.selectOption('#donnees select[data-chemin="g/cas"]', T1.cas); await calmeP(g);
        const gid = await g.evaluate((m) => { const o = [...document.querySelectorAll('#donnees select[data-chemin="g/grue"] option')].find((x) => x.textContent.startsWith(m + ' ·')); return o && o.value; }, T1.modele);
        await g.selectOption('#donnees select[data-chemin="g/grue"]', gid); await calmeP(g);
        await taper(g, '#donnees input[data-chemin="g/periode/debut"]', T1.debut);
        await taper(g, '#donnees input[data-chemin="g/periode/fin"]', T1.fin);
        await taper(g, '#donnees input[data-chemin="g/hsc_m"]', String(T1.hsc_m));
        await onglet(g, 'dessin', tel);
        for (const [k, v] of Object.entries(T1.prix_forces)) {
          await taper(g, `#stage input[data-chemin="g/forces/${k}/prix"]`, String(v));
          await taper(g, `#stage input[data-chemin="g/forces/${k}/justification"]`, 'devis du loueur');
        }
        const ligne = await g.evaluate((VIS) => { const l = document.querySelector('#stage #pg-l-MONT'); if (!l || !l.checkVisibility(VIS)) return null;
          l.scrollIntoView({ block: 'center' }); const r = l.getBoundingClientRect(); const i = l.querySelector('input.pg-in.force');
          return { force: l.classList.contains('force') && !!i, dedans: r.left >= -0.5 && r.right <= innerWidth + 0.5 && r.height >= 24, carte: getComputedStyle(l).display === 'grid' }; }, VIS);
        await g.screenshot({ path: path.join(OUT, `site_prix_grues_detail_${fmt}.png`) });
        await onglet(g, 'resultat', tel);
        const t1 = await totalVu(g);
        const attendu = eur(T1.attendu.total_arrondi);
        verif(`prix_grues · ${fmt} : sans base, une seule action (« Importer la base de départ ») ; la base de test importée, T1 joué comme un utilisateur — le total lu à l'écran est ${attendu} ; `
          + 'la ligne « Transport + montage » forcée (orange) est dans l\'écran' + (tel ? ', en CARTE (grille) au téléphone' : ''),
          vide && !!t1 && t1.texte === attendu && t1.dedans && !!ligne && ligne.force && ligne.dedans && (!tel || ligne.carte) && !erreurs.length,
          JSON.stringify({ vide, t1, ligne, erreurs: erreurs.slice(0, 2) }));
        await g.screenshot({ path: path.join(OUT, `site_prix_grues_resultat_${fmt}.png`) });
        verif(`prix_grues · ${fmt} : la page ne déborde pas en largeur (le tableau défile dans son cadre)`, !(await deborde(g)));
        // la page Fondations : valider l'ancien retour de la case de T1, le calcul le prend
        await onglet(g, 'donnees', tel);
        await g.click('#donnees button[data-chemin="page"][data-valeur="fondations"]'); await calmeP(g);
        await g.click('#donnees button[data-chemin="vf/demolition"][data-valeur="avec"]').catch(() => {}); await calmeP(g);
        await onglet(g, 'dessin', tel);
        await g.click(`#stage button[data-chemin="vf/case"][data-valeur="${T1.modele}|Dalle sur sol"]`); await calmeP(g);
        await onglet(g, 'resultat', tel);
        await g.click('#resultat button[data-chemin="b/fond/retour/H02"][data-valeur="valide"]'); await calmeP(g);
        await g.screenshot({ path: path.join(OUT, `site_prix_grues_fondations_${fmt}.png`) });
        await onglet(g, 'donnees', tel);
        await g.click('#donnees button[data-chemin="page"][data-valeur="calcul"]'); await calmeP(g);
        await onglet(g, 'resultat', tel);
        const t2 = await totalVu(g);
        verif(`prix_grues · ${fmt} : l'ancien retour validé sur la page Fondations change le total du calcul (${attendu} → un autre total, lu à l'écran)`,
          !!t2 && t2.dedans && t2.texte !== attendu && /€$/.test(t2.texte), JSON.stringify({ t2 }));
        // la page Base des prix : le tableau du catalogue, ses cases
        await onglet(g, 'donnees', tel);
        await g.click('#donnees button[data-chemin="page"][data-valeur="base"]'); await calmeP(g);
        await onglet(g, 'dessin', tel);
        const tab = await g.evaluate((VIS) => { const t = document.querySelector('#stage table.pg-base'); if (!t || !t.checkVisibility(VIS)) return null;
          const c = t.querySelectorAll('input.pg-in[data-chemin^="b/grue/"]'); const r = t.closest('.pg-tab-w').getBoundingClientRect();
          return { cases: c.length, dedans: r.left >= -0.5 && r.right <= innerWidth + 0.5 }; }, VIS);
        await g.screenshot({ path: path.join(OUT, `site_prix_grues_base_${fmt}.png`) });
        verif(`prix_grues · ${fmt} : la Base des prix montre le catalogue (des dizaines de cases de prix), son cadre dans l'écran, la page sans débord`,
          !!tab && tab.cases > 50 && tab.dedans && !(await deborde(g)), JSON.stringify(tab));
        // l'ÉCHANGE avec le loueur (§ 7) : le bloc du dossier dans l'écran ; « Préparer le fichier » rend le classeur (PC) ; le
        // fichier REMPLI (tests/donnees, la demande du Loueur A modifiée comme par un loueur) ouvre la page de contrôle — le
        // tableau des changements VISIBLE, en cartes au téléphone ; « Appliquer » ramène à la base, le dossier dit le fichier reçu
        await onglet(g, 'resultat', tel);
        const blocE = await g.evaluate((VIS) => { const e = document.querySelector('#resultat .pg-echange'); if (!e || !e.checkVisibility(VIS)) return null;
          e.scrollIntoView({ block: 'nearest' }); const r = e.getBoundingClientRect();
          return { dedans: r.left >= -0.5 && r.right <= innerWidth + 0.5, prep: !!e.querySelector('[data-telecharger="fichier_loueur"]'),
            mail: (e.querySelector('a[href^="mailto:"]') || {}).href || '' }; }, VIS);
        let xlsx = null;
        if (fmt === 'pc') {
          const [dl] = await Promise.all([g.waitForEvent('download', { timeout: 300000 }), g.click('#resultat [data-telecharger="fichier_loueur"]')]);
          const f = path.join(OUT, 'site_prix_grues_demande.xlsx');
          await dl.saveAs(f);
          xlsx = { nom: dl.suggestedFilename(), zip: fsP.readFileSync(f).subarray(0, 2).toString('latin1') === 'PK' };
        }
        verif(`prix_grues · ${fmt} : le dossier du loueur porte l'échange (préparer, écrire le mail, importer) dans l'écran`
          + (fmt === 'pc' ? ' ; « Préparer le fichier » rend DEMANDE_PRIX_2027_LOUEUR_A.xlsx' : ''),
          !!blocE && blocE.dedans && blocE.prep && /subject=Mise%20%C3%A0%20jour/.test(blocE.mail)
          && (fmt !== 'pc' || (!!xlsx && xlsx.zip && /^DEMANDE_PRIX_20\d\d_LOUEUR_A\.xlsx$/.test(xlsx.nom))), JSON.stringify({ blocE, xlsx }));
        await g.setInputFiles('#pg-import-loueur', path.join(__dirname, '..', '..', 'tests', 'donnees', 'prix_grues_loueur_a_rempli.xlsx'));
        await calmeP(g);
        await onglet(g, 'dessin', tel);
        const ctl = await g.evaluate((VIS) => { const t = document.querySelector('#stage table.pg-ctl'); if (!t || !t.checkVisibility(VIS)) return null;
          const l = [...t.querySelectorAll('tbody tr:not(.pg-grp)')].filter((x) => x.checkVisibility(VIS));
          const c = l[0] && l[0].getBoundingClientRect();
          return { lignes: l.length, cases: t.querySelectorAll('input[type=checkbox][data-chemin^="imp/choix/"]').length,
            dedans: !!c && c.left >= -0.5 && c.right <= innerWidth + 0.5 && c.height >= 24, carte: !!l[0] && getComputedStyle(l[0]).display === 'grid' }; }, VIS);
        await g.screenshot({ path: path.join(OUT, `site_prix_grues_controle_${fmt}.png`) });
        verif(`prix_grues · ${fmt} : le fichier reçu ouvre le CONTRÔLE avant import — les changements visibles, chacun avec sa case « appliquer »`
          + (tel ? ', en cartes au téléphone' : ''), !!ctl && ctl.lignes >= 15 && ctl.cases === 13 && ctl.dedans && (!tel || ctl.carte)
          && !(await deborde(g)), JSON.stringify(ctl));
        await onglet(g, 'resultat', tel);
        await g.click('#resultat button[data-chemin="imp/appliquer"]'); await calmeP(g);
        const apres = await g.evaluate((VIS) => { const e = document.querySelector('#resultat .pg-echange'); return !!e && e.checkVisibility(VIS)
          && /Dernier fichier reçu/.test(e.textContent) && /changement/.test(e.textContent) && !!e.querySelector('[data-chemin="b/import/annuler"]'); }, VIS);
        verif(`prix_grues · ${fmt} : « Appliquer » ramène à la Base des prix ; le dossier dit le fichier reçu et propose « Annuler le dernier import »`,
          apres && !erreurs.length, JSON.stringify({ apres, erreurs: erreurs.slice(0, 2) }));
        if (fmt === 'pc') {
          await onglet(g, 'donnees', tel);
          await g.click('#donnees button[data-chemin="page"][data-valeur="calcul"]'); await calmeP(g);
          const [dl] = await Promise.all([g.waitForEvent('download', { timeout: 300000 }), g.click('#resultat [data-telecharger="note_pdf"]')]);
          const f = path.join(OUT, 'site_prix_grues_rapport.pdf');
          await dl.saveAs(f);
          const txt = require('child_process').spawnSync('pdftotext', [f, '-'], { encoding: 'utf8' }).stdout || '';
          verif('prix_grues · pc : « Imprimer le rapport » rend le rapport PDF de la grue — « Ce qui est calculé · Grue tour », le détail, le total lu dans le PDF',
            /\.pdf$/.test(dl.suggestedFilename()) && /Ce qui est calculé/.test(txt) && /Total HTVA/.test(txt), JSON.stringify({ nom: dl.suggestedFilename(), n: txt.length }));
        }
      } catch (e) {
        verif(`prix_grues · ${fmt} : le parcours se joue jusqu'au bout`, false, String(e).slice(0, 400));
      } finally {
        await c.close();
      }
    }
  }

  // ---------------------------------------------------------------- l'établi compact des DALLES, et l'ancien module Prédalles
  // La COLONNE DE GAUCHE COMPACTE (docs/site/DALLES_FUSION.md § 1, revue avec l'ingénieur le 09/11/2026) : ni titre
  // « Données », ni « DALLES (1) », ni arborescence — la LIGNE de la dalle ouverte dans l'EN-TÊTE du panneau, à côté
  // d'« Annuler » et « Rétablir » : son NOM en champ (un clic, et on le renomme ; Entrée valide, Échap rend l'ancien nom,
  // vide refusé — la liste, la tête des résultats, la confirmation de « Supprimer » et la note enregistrée suivent), la
  // LISTE des dalles (un menu : l'ouverte cochée, « Ajouter une dalle » ; le compte dès deux), COPIER, SUPPRIMER
  // (confirmé, éteint quand elle est seule) ; les rubriques tout en haut des données ; le type « Prédalle »
  // fait apparaître h_p et le complément coulé (§ 2.2).
  // Les fonctions aux places de la poutre (REFONTE_ETABLI.md) : un bloc par section (« Données incomplètes » sans
  // effort), un clic sur une couche du DESSIN qui la déplie dans les données, la section courante que le dessin et les
  // résultats suivent (la vue garde son genre : du plan au plan), « ↺ » qui rend un axe saisi à l'automatique. Au
  // téléphone, la ligne est en tête de l'onglet Données, ses boutons au doigt ; un appui sur le nom y pose le curseur.
  // L'ancien module PRÉDALLES (§ 2.4) : sa page REDIRIGE vers celle des dalles en gardant l'adresse ; une ancienne note en
  // mémoire s'y ouvre en mode prédalle (le moteur des dalles reçoit « dalle » et l'état {predalles} tel quel), devient
  // une note « dalle », rien de perdu ; la carte de l'accueil vise déjà la page des dalles.
  //   filtre « plaques » : les deux ; « module:dalle » et « module:predalle » rejouent le leur (après le contrôle commun).
  const PLAQUES = ['dalle', 'predalle'].filter((k) => !FILTRE || FILTRE === 'plaques' || FILTRE === `module:${k}`);
  for (const cle of PLAQUES) {
    const c = await b.newContext({ viewport: { width: 1440, height: 900 } });
    // ce que la page envoie au moteur (module, action, forme de l'état) : lu au passage, sans rien changer
    await c.addInitScript(() => {
      const W = window.Worker;
      window.Worker = class extends W {
        postMessage(m) {
          try { const q = JSON.parse(m.requete); (window.__envois = window.__envois || []).push({ module: q.module, action: q.action, predalles: !!(q.etat && q.etat.predalles), dalles: !!(q.etat && q.etat.dalles) }); } catch (e) { /* pas une requête */ }
          super.postMessage(m);
        }
      };
    });
    const g = await c.newPage();
    g.erreurs = [];
    g.on('pageerror', (e) => g.erreurs.push(e.message));
    g.on('console', (m) => { if (m.type() === 'error') g.erreurs.push(m.text().slice(0, 300)); });
    const pretG = (o) => pretEcran(g, o);
    const tranquille = () => g.waitForFunction(() => !document.querySelector('.calcule.on'), null, { timeout: 60000 });
    const ouvrirRub = async (k) => {
      if (!(await g.$eval(`#donnees .sec[data-sec="${k}"]`, (x) => x.classList.contains('open')))) await g.click(`#donnees .sec[data-sec="${k}"] > .sechd`);
      await g.waitForTimeout(80);
    };
    const saisir = async (s, v) => {
      await g.fill(s, v);
      await g.press(s, 'Enter');
      await tranquille();
      await g.waitForTimeout(150);
    };
    const sync = () => g.evaluate(() => ({ vue: document.querySelector('#vues .on')?.dataset.vue,
      blocs: [...document.querySelectorAll('#resultat .et-bloc')].filter((x) => !x.hidden).map((x) => x.dataset.section),
      arm: document.querySelector('#donnees .et-arm.on')?.dataset.section }));
    // la LIGNE de l'élément (en-tête du panneau de gauche) : la liste des dalles (les noms, l'ouverte cochée d'une étoile),
    // le nom en champ, son état (nombre, compte du bouton, supprimer allumé ?) ; le titre des résultats ; la note en mémoire
    const LIGNE = '.panel.left .phead .et-elt .et-elsel', NOM = `${LIGNE} input.et-elt-nom`;
    const liste = () => g.$$eval(`${LIGNE} .et-elt-liste .et-mn-l [data-activer]`,
      (x) => x.map((b) => b.querySelector('.nom').textContent + (b.classList.contains('on') && b.getAttribute('aria-checked') === 'true' ? '*' : '')).join());
    const nomElt = () => g.$eval(NOM, (x) => x.value);
    const titreRp = () => g.$eval('#resultat .et-rp b', (x) => x.textContent);
    const etatLigne = () => g.evaluate((s) => { const l = document.querySelector(s);
      return { n: l.dataset.elements, compte: (l.querySelector('.et-elt-liste .et-mn-b .n') || {}).textContent || '', supprimer: !l.querySelector('[data-supprimer]').disabled,
        confirmer: l.querySelector('[data-supprimer]').dataset.confirmer }; }, LIGNE);
    const lireToast = () => g.evaluate(() => { const t = document.getElementById('toast'); return { vu: t.checkVisibility(), texte: t.textContent, erreur: t.classList.contains('erreur') }; });
    const noteMemoire = () => g.evaluate(() => { const id = new URLSearchParams(location.search).get('note'); const n = JSON.parse(localStorage.getItem('stab.notes.v1') || '{}')[id];
      return n ? { module: n.module, dalles: n.etat && n.etat.dalles ? n.etat.dalles.map((d) => `${d.nom}:${d.type}${d.h_pre !== undefined ? ':' + d.h_pre : ''}`).join() : JSON.stringify(n.etat).slice(0, 80) } : null; });
    try {
      if (cle === 'predalle') {
        // une ancienne note du module Prédalles, semée dans ce navigateur (son état : celui de l'ancien module, {predalles})
        await ouvrir(g, `${BASE}/index.html`);
        await g.evaluate(() => { const k = 'stab.notes.v1', notes = JSON.parse(localStorage.getItem(k) || '{}'), t = Date.now() + 60000;
          notes['ancienne-predalle'] = { id: 'ancienne-predalle', module: 'predalle', nom: 'Ancienne note prédalles', chantier: 'Réalex', dossier: '', indice: 'A', cree: t, modifie: t,
            etat: { version: 1, predalles: [{ nom: 'Ancienne P1', h_pre: 6 }], actif: 0 }, resume: null, vignette: '' };
          localStorage.setItem(k, JSON.stringify(notes)); });
        await g.reload();
        await g.waitForTimeout(300);
        const carte = await g.$eval('#recentes .rcard', (a) => a.getAttribute('href'));
        verif('plaques predalle : à l\'accueil, la carte d\'une ancienne note « Prédalles » vise la page des dalles (js/notes.js, table des alias « vers » de js/modules.js)',
          carte === 'dalle?note=ancienne-predalle', carte);
        await pretG({ apres: await ouvrir(g, `${BASE}/predalle?note=ancienne-predalle`) });
        await tranquille();
        const u = new URL(g.url());
        const ouverte = await g.evaluate((echec) => {
          const on = document.querySelector('#donnees button.on[data-chemin="type"]'), h = document.querySelector('#donnees input[data-chemin="h_pre"]');
          const avis = document.querySelector('#resultat .pbody > .et-rp + .msg');
          return { avis: avis && avis.checkVisibility({ visibilityProperty: true, opacityProperty: true }) ? avis.textContent : '',
            module: document.body.dataset.module, nomNote: document.getElementById('nom-note').value,
            nom: (document.querySelector('.panel.left .phead .et-elt input.et-elt-nom') || {}).value, titre: (document.querySelector('#resultat .et-rp b') || {}).textContent,
            type: on && on.dataset.valeur, hPre: h && h.value, erreur: echec, envois: (window.__envois || []).slice(0, 2) };
        }, !!(await echecEcran(g)));
        const mem = await noteMemoire();
        verif('plaques predalle : « predalle?note=… » redirige vers « dalle?note=… » (l\'adresse gardée) ; le moteur reçoit « dalle » et l\'état {predalles} tel quel',
          u.pathname.endsWith('/dalle') && u.searchParams.get('note') === 'ancienne-predalle' && ouverte.module === 'dalle' && !ouverte.erreur
          && ouverte.envois.length >= 1 && ouverte.envois[0].module === 'dalle' && ouverte.envois[0].action === 'calculer' && ouverte.envois[0].predalles && !ouverte.envois[0].dalles,
          JSON.stringify({ url: `${u.pathname}${u.search}`, ...ouverte }));
        verif('plaques predalle : l\'ancienne note s\'ouvre en PRÉDALLE (type prédalle, h_p = 6 cm, « Ancienne P1 » dans la ligne de l\'élément et en tête des résultats, son nom de note) et devient une note « dalle » en mémoire — rien de perdu',
          ouverte.nomNote === 'Ancienne note prédalles' && ouverte.nom === 'Ancienne P1' && ouverte.titre === 'Ancienne P1' && ouverte.type === 'predalle' && ouverte.hPre === '6'
          && mem && mem.module === 'dalle' && mem.dalles === 'Ancienne P1:predalle:6', JSON.stringify({ ouverte, mem }));
        // une note d'avant la règle de position (13/11/2026, beton/position.py) : l'avis le dit, une fois (lot 3 — le harnais
        // suit la phrase : c'était l'avis du 09/11/2026, « les deux directions d'armature sont désormais posées l'une sur l'autre »)
        verif('plaques predalle : l\'ancienne note dit, en tête du résultat, « Note d\'avant le 13/11/2026 : les armatures sont désormais placées selon la règle du bureau … » (visible)',
          /^Note d'avant le 13\/11\/2026 : les armatures sont désormais placées selon la règle du bureau/.test(ouverte.avis), ouverte.avis);
        await g.screenshot({ path: path.join(OUT, 'site_plaques_predalle_relue.png') });
        // une note NEUVE demandée à l'ancienne adresse (un vieux lien) : le nom et le chantier arrivent sur les dalles,
        // qui créent la note (l'adresse devient « ?note=… », comme pour toute note demandée par « ?nom= »)
        await pretG({ apres: await ouvrir(g, `${BASE}/predalle?nom=Essai%20pr%C3%A9dalle&chantier=R%C3%A9alex`) });
        const u2 = new URL(g.url());
        const neuve = await g.evaluate(() => { const id = new URLSearchParams(location.search).get('note'); const n = JSON.parse(localStorage.getItem('stab.notes.v1') || '{}')[id];
          return { nom: document.getElementById('nom-note').value, fil: document.getElementById('fil-chantier').textContent, module: n && n.module, enregistree: n && n.nom }; });
        verif('plaques predalle : « predalle?nom=…&chantier=… » arrive sur la page des dalles, le nom et le chantier repris, la note créée en « dalle »',
          u2.pathname.endsWith('/dalle') && !!u2.searchParams.get('note') && neuve.nom === 'Essai prédalle' && neuve.fil.includes('Réalex')
          && neuve.module === 'dalle' && neuve.enregistree === 'Essai prédalle', JSON.stringify({ url: `${u2.pathname}${u2.search}`, ...neuve }));
        // (une adresse sans note ni nom : la page des dalles, telle quelle)
        await pretG({ apres: await ouvrir(g, `${BASE}/predalle`) });
        verif('plaques predalle : « predalle » seul mène à « dalle »', /\/dalle$/.test(new URL(g.url()).pathname), g.url());
        // ---- LOT 5 (14/11/2026) : le JOINT des prédalles et ses BARRES DE COUTURE, aux trois formats (R1) ----
        // Une note neuve en « Prédalle » (h = 20 cm, h_p = 6 cm), M_x,inf = 30 et M_y,inf = 20 kN·m/m : le cas calculé à la
        // main de tests/test_api_web_dalle.py § 14 — au joint, d = 20 − 7,5 = 12,5 cm et A_s,néc = 800 > 785 mm² (102 %,
        // rouge), quand la pleine prédalle tient (690 ≤ 785 mm²). Ce que l'œil voit : le bloc dans l'écran, la barre de
        // couture dessinée À SA LONGUEUR (2 × 550 mm : 733 pour la peau de 1 000 dessinée, centrée sur le joint) et sous le
        // doigt ; la toucher ouvre SA ligne dans « Armatures ».
        const txtJ = (s) => String(s || '').replace(/[\s  ]+/g, ' ').trim();
        const lireJoint = (p) => p.evaluate(() => {
          const vis = (e) => !!e && e.checkVisibility({ visibilityProperty: true, opacityProperty: true });
          const tx = (e) => (e ? e.textContent : '').replace(/[\s  ]+/g, ' ').trim();
          const inf = document.querySelector('#donnees .et-nap[data-nappe="inf"]'), cout = document.querySelector('#donnees .et-cout');
          const piece = cout && cout.querySelector('.et-piece[data-cible="s0.joint-0"]');
          const d = piece && piece.querySelector('select[data-chemin="sections/0/couture/d"]'), e = piece && piece.querySelector('input[data-chemin="sections/0/couture/esp"]');
          const r = cout && cout.getBoundingClientRect(), j = document.querySelector('#resultat .el.vc[data-calcul="s0-joint"]');
          return { dansInf: !!inf && !!cout && [...inf.querySelectorAll(':scope > .et-grp')].pop() === cout, vu: vis(cout),
            dedans: !!r && r.width > 0 && r.left >= -0.5 && r.right <= innerWidth + 0.5, tete: cout ? [...cout.querySelectorAll('.et-gh > span')].map(tx).join(' | ') : '',
            tag: tx(piece && piece.querySelector('.et-tag')), d: d ? d.value : null, dVu: vis(d), e: e ? e.value : null, eVu: vis(e),
            raz: vis(cout && cout.querySelector('.et-raz[data-chemin="sections/0/couture"]')),
            lignes: [...document.querySelectorAll('#resultat .et-bloc:not([hidden]) .el.vc')].map((x) => tx(x.querySelector('.l1 b'))),
            joint: j ? { vu: vis(j), prof: tx(j.querySelector('.prof')), pct: tx(j.querySelector('.pct')), rouge: !!j.querySelector('.pct.r'), cmp: tx(j.querySelector('.cmp')) } : null,
            bloc: (document.querySelector('#resultat .et-bloc:not([hidden])') || {}).className || '' };
        });
        // le dessin du joint, MESURÉ à l'écran : la barre (son tracé) rapportée à la peau dessinée, son milieu, un point
        // au quart de la barre (au milieu passe l'axe du joint) — dans la vue et sous le doigt
        const lireDessin = (p) => p.evaluate(() => {
          const j = document.querySelector('#stage .view.on g[data-joint="x"]');
          const l = j && j.querySelector('[data-sel="s0.joint-0"] line'), bt = j && j.querySelector('.pc.beton rect');
          if (!l || !bt) return { j: !!j, l: !!l, b: !!bt };
          const rl = l.getBoundingClientRect(), rb = bt.getBoundingClientRect(), st = document.getElementById('stage').getBoundingClientRect();
          const x = rl.left + rl.width / 4, y = rl.top + rl.height / 2, sous = document.elementFromPoint(x, y);
          return { j: true, vu: l.checkVisibility({ visibilityProperty: true, opacityProperty: true }), ratio: rb.width ? +(rl.width / rb.width).toFixed(3) : 0,
            larg: Math.round(rl.width), centre: rb.width ? +(((rl.left + rl.right) / 2 - rb.left) / rb.width).toFixed(3) : 0,
            dansVue: x >= Math.max(0, st.left) && x <= Math.min(innerWidth, st.right) && y >= Math.max(0, st.top) && y <= Math.min(innerHeight, st.bottom),
            sousDoigt: !!sous && !!sous.closest('[data-sel="s0.joint-0"]'), x: Math.round(x), y: Math.round(y),
            cotes: [...j.querySelectorAll('text')].filter((t) => t.textContent.trim() === '550').length };
        });
        const choixCouture = (p) => p.evaluate(() => {
          const v = (e) => !!e && e.checkVisibility({ visibilityProperty: true, opacityProperty: true });
          const tx = (e) => (e ? e.textContent : '').replace(/[\s  ]+/g, ' ').trim();
          const pc = document.querySelector('#donnees .et-piece[data-cible="s0.joint-0"]');
          // d'une traite : le premier et le dernier caractère de la valeur sur la même ligne (lot 5 : la colonne des valeurs,
          // 132 px, coupait la pose et la longueur en deux lignes)
          const uneLigne = (e) => {
            if (!e) return false;
            const w = document.createTreeWalker(e, NodeFilter.SHOW_TEXT), ns = [];
            while (w.nextNode()) if (w.currentNode.data.trim()) ns.push(w.currentNode);
            if (!ns.length) return false;
            const r = document.createRange(), a = ns[0], z = ns[ns.length - 1];
            r.setStart(a, 0); r.setEnd(a, 1);
            const t0 = r.getBoundingClientRect().top;
            r.setStart(z, z.data.length - 1); r.setEnd(z, z.data.length);
            return Math.abs(r.getBoundingClientRect().top - t0) < 4;
          };
          return { arm: document.querySelector('#donnees .sec[data-sec="arm"]').classList.contains('open'), cible: !!pc && pc.classList.contains('et-cible'),
            det: v(pc && pc.querySelector('.et-det')), pose: tx(pc && pc.querySelector('.et-cout-pose')), longueur: tx(pc && pc.querySelector('.et-cout-l')),
            uneLigne: !!pc && [pc.querySelector('.et-cout-pose'), pc.querySelector('.et-cout-l')].every(uneLigne),
            sel: [...new Set([...document.querySelectorAll('#stage .view.on [data-sel].et-sel')].map((x) => x.dataset.sel))].join(), barre: v(document.querySelector('.et-bp')) };
        });
        const coutureMem = () => g.evaluate(() => { const id = new URLSearchParams(location.search).get('note'); const n = JSON.parse(localStorage.getItem('stab.notes.v1') || '{}')[id];
          return n && n.etat && n.etat.dalles ? JSON.stringify(n.etat.dalles[0].sections[0].couture) : 'absente'; });
        const POSE_J = /^hp \+ ½ Ø = 6 \+ 0,5 = 6,5 cm$/, LONG_J = /^2 × 55 cm · l0 = 536 mm$/;
        await pretG({ apres: await ouvrir(g, `${BASE}/dalle?nom=Joint%20des%20pr%C3%A9dalles&chantier=R%C3%A9alex`) });
        await tranquille();
        await ouvrirRub('dl');
        await g.click('#donnees button[data-chemin="type"][data-valeur="predalle"]');
        await tranquille();
        await ouvrirRub('so');
        await saisir('#donnees input[data-chemin="sections/0/Mx_inf"]', '30');
        await saisir('#donnees input[data-chemin="sections/0/My_inf"]', '20');
        await ouvrirRub('arm');
        const jPc = await lireJoint(g);
        verif('plaques predalle · joint : « Armatures » montre les BARRES DE COUTURE à la fin de l\'armature inférieure (« Barres de couture | joint X | As néc. 800 mm² », repère C, Ø10 · 100 mm : la base secondaire reprise en barres, sans ↺), dans la colonne',
          jPc.dansInf && jPc.vu && jPc.dedans && jPc.tete === 'Barres de couture | joint X | As néc. 800 mm²' && jPc.tag === 'C' && jPc.d === '10' && jPc.dVu
          && jPc.e === '100' && jPc.eVu && !jPc.raz, JSON.stringify(jPc));
        verif('plaques predalle · joint : le résultat a sa ligne « Joint X » sous l\'inférieure X — « Ø10/100 », « As,néc = 800 > As = 785 mm² », ROUGE à 102 % ; la section est non conforme (la pleine prédalle tenait)',
          jPc.lignes.join() === 'Hauteur,Inférieure Y,Inférieure X,Joint X,Supérieure Y,Supérieure X' && !!jPc.joint && jPc.joint.vu && jPc.joint.prof === 'Ø10/100'
          && jPc.joint.pct === '102 %' && jPc.joint.rouge && jPc.joint.cmp === 'As,néc = 800 > As = 785 mm²' && /\bnok\b/.test(jPc.bloc), JSON.stringify(jPc));
        await g.click('#resultat .el.vc[data-calcul="s0-joint"]');
        await g.waitForTimeout(250);
        const fenJ = await g.evaluate(() => { const f = document.getElementById('ck-s0-joint');
          return { vu: !!f && f.checkVisibility({ visibilityProperty: true, opacityProperty: true }), t: f ? f.textContent : '' }; });
        await g.screenshot({ path: path.join(OUT, 'site_plaques_predalle_joint_fenetre.png') });
        await g.keyboard.press('Escape');
        await g.waitForTimeout(150);
        const tFen = txtJ(fenJ.t);
        verif('plaques predalle · joint : la ligne ouvre SA fenêtre de calcul — l\'axe des barres de couture (« sur la prédalle »), puis la longueur : l₀ = max(1,5 × 357 ; 200), ⌈53,6⌉ → 55 cm, « 55 cm · 110 cm en tout »',
          fenJ.vu && tFen.includes('barres de couture, sur la prédalle') && tFen.includes('max(1,5 × 357 ; 200)') && tFen.includes('⌈53,6⌉') && tFen.includes('55 cm · 110 cm en tout'),
          JSON.stringify({ vu: fenJ.vu, t: tFen.slice(0, 400) }));
        // le DESSIN → les données : « Armatures » refermée d'abord (une autre rubrique ouverte), le dessin doit la rouvrir
        await ouvrirRub('so');
        if (await g.$('#vues [data-vue="c0"]')) { await g.click('#vues [data-vue="c0"]'); await g.waitForTimeout(250); }
        const dPc = await lireDessin(g);
        if (dPc.x !== undefined) await g.mouse.click(dPc.x, dPc.y);
        await g.waitForTimeout(350);
        const sPc = await choixCouture(g);
        await g.screenshot({ path: path.join(OUT, 'site_plaques_predalle_joint_pc.png') });
        verif('plaques predalle · joint · PC 1440 : sous les deux coupes, le joint — la barre de couture À SA LONGUEUR (73,3 % de la peau dessinée : 2 × 550 mm pour 1 000), centrée sur le joint, ses deux longueurs cotées « 550 », dans la vue et sous le pointeur',
          dPc.vu && Math.abs(dPc.ratio - 0.733) <= 0.01 && Math.abs(dPc.centre - 0.5) <= 0.01 && dPc.larg >= 80 && dPc.dansVue && dPc.sousDoigt && dPc.cotes === 2, JSON.stringify(dPc));
        verif('plaques predalle · joint · PC 1440 : un clic sur la barre de couture rouvre « Armatures » et y déplie SA ligne (la pose « hp + ½ Ø = 6 + 0,5 = 6,5 cm », la longueur « 2 × 55 cm · l0 = 536 mm », chacune d\'une traite, sur une ligne) ; la barre s\'éclaire, sans barre de couche (sa position se calcule)',
          sPc.arm && sPc.cible && sPc.det && POSE_J.test(sPc.pose) && LONG_J.test(sPc.longueur) && sPc.uneLigne && sPc.sel === 's0.joint-0' && !sPc.barre, JSON.stringify(sPc));
        // RÉGLER la couture : Ø12 (des barres saisies, l'espacement de l'automatique gardé), puis « ↺ » (l'automatique)
        await g.selectOption('#donnees select[data-chemin="sections/0/couture/d"]', '12');
        await tranquille();
        await g.waitForTimeout(250);
        const j12 = await lireJoint(g), m12 = await coutureMem();
        const razJ = await g.$('#donnees .et-raz[data-chemin="sections/0/couture"]');
        if (razJ) { await razJ.click(); await tranquille(); await g.waitForTimeout(250); }
        const jAuto = await lireJoint(g), mAuto = await coutureMem();
        verif('plaques predalle · joint : Ø12 choisi — des barres SAISIES (« ↺ » paraît, l\'espacement 100 gardé), la ligne « Joint X » dit Ø12/100, la note garde {d: 12, esp: 100} ; « ↺ » rend l\'automatique (Ø10 · 100, la note : null)',
          j12.d === '12' && j12.e === '100' && j12.raz && !!j12.joint && j12.joint.prof === 'Ø12/100' && m12 === '{"d":12,"esp":100}'
          && jAuto.d === '10' && jAuto.e === '100' && !jAuto.raz && !!jAuto.joint && jAuto.joint.prof === 'Ø10/100' && mAuto === 'null', JSON.stringify({ j12, m12, jAuto, mAuto }));
        // les MÊMES, à la tablette (au doigt) et au téléphone : la même note (le stockage du navigateur du PC repris)
        for (const [fmt, opts] of [['tablette 1024', { viewport: { width: 1024, height: 768 }, hasTouch: true }],
          ['téléphone', { viewport: { width: 390, height: 844 }, deviceScaleFactor: 2, isMobile: true, hasTouch: true }]]) {
          const cf = await b.newContext({ ...opts, storageState: await c.storageState() });
          const f = await cf.newPage();
          f.erreurs = [];
          f.on('pageerror', (e) => f.erreurs.push(e.message));
          await pretEcran(f, { apres: await ouvrir(f, g.url()) });
          await f.waitForFunction(() => !document.querySelector('.calcule.on'), null, { timeout: 60000 });
          const onglet = async (k) => { const o = await f.$(`.mtabs [data-onglet="${k}"]`); if (o && await o.isVisible()) { await o.tap(); await f.waitForTimeout(300); } };
          const rubrique = async (k) => {
            if (!(await f.$eval(`#donnees .sec[data-sec="${k}"]`, (x) => x.classList.contains('open')))) await f.tap(`#donnees .sec[data-sec="${k}"] > .sechd`);
            await f.waitForTimeout(150);
          };
          await onglet('donnees');
          await rubrique('arm');
          await f.$eval('#donnees .et-cout', (x) => x.scrollIntoView({ block: 'center' }));
          await f.waitForTimeout(200);
          const jf = await lireJoint(f);
          await f.screenshot({ path: path.join(OUT, `site_plaques_predalle_joint_${fmt.split(' ')[0]}_couture.png`) });
          await onglet('resultat');
          await f.$eval('#resultat .el.vc[data-calcul="s0-joint"]', (x) => x.scrollIntoView({ block: 'center' }));
          await f.waitForTimeout(200);
          const rf = await lireJoint(f);
          await onglet('donnees');
          await rubrique('so');
          await onglet('dessin');
          if (await f.$('#vues [data-vue="c0"]') && await f.isVisible('#vues [data-vue="c0"]')) { await f.tap('#vues [data-vue="c0"]'); await f.waitForTimeout(300); }
          await f.$eval('#stage .view.on g[data-joint="x"]', (x) => x.scrollIntoView({ block: 'center' })).catch(() => {});
          await f.waitForTimeout(250);
          const df = await lireDessin(f);
          if (df.x !== undefined) await f.touchscreen.tap(df.x, df.y);
          await f.waitForTimeout(400);
          const selF = await f.evaluate(() => [...new Set([...document.querySelectorAll('#stage .view.on [data-sel].et-sel')].map((x) => x.dataset.sel))].join());
          await f.screenshot({ path: path.join(OUT, `site_plaques_predalle_joint_${fmt.split(' ')[0]}_dessin.png`) });
          await onglet('donnees');
          await f.waitForTimeout(250);
          const sf = await choixCouture(f);
          verif(`plaques predalle · joint · ${fmt} : les barres de couture dans « Armatures » (Ø10 · 100 mm, repère C), tenues dans l'écran ; la ligne « Joint X » des résultats (Ø10/100, rouge à 102 %)`,
            jf.vu && jf.dedans && jf.tete === 'Barres de couture | joint X | As néc. 800 mm²' && jf.tag === 'C' && jf.d === '10' && jf.dVu && jf.e === '100' && jf.eVu
            && !!rf.joint && rf.joint.vu && rf.joint.prof === 'Ø10/100' && rf.joint.pct === '102 %' && rf.joint.rouge, JSON.stringify({ jf, rf: rf.joint }));
          verif(`plaques predalle · joint · ${fmt} : le dessin du joint, la barre À SA LONGUEUR (73,3 % de la peau, centrée), dans la vue et sous le doigt ; un appui l'éclaire et, dans « Armatures » rouverte, déplie SA ligne (la pose, la longueur, chacune sur une ligne)`,
            df.vu && Math.abs(df.ratio - 0.733) <= 0.01 && Math.abs(df.centre - 0.5) <= 0.01 && df.larg >= 60 && df.dansVue && df.sousDoigt && df.cotes === 2
            && selF === 's0.joint-0' && sf.arm && sf.cible && sf.det && POSE_J.test(sf.pose) && LONG_J.test(sf.longueur) && sf.uneLigne, JSON.stringify({ df, selF, sf }));
          verif(`plaques predalle · joint · ${fmt} : aucune erreur JavaScript`, !f.erreurs.length, f.erreurs.join(' | ').slice(0, 300));
          await cf.close();
        }
      } else {
        const nom = 'Dalle 1', dims = '100 × 20 cm';
        await ouvrir(g, `${BASE}/index.html`);
        const m0 = await montage(g);
        await Promise.all([g.waitForNavigation(), g.click(`.tile[data-module="${cle}"]`)]);
        await pretG({ apres: m0 });
        // 1. la colonne de gauche compacte : ni titre, ni arborescence ; la LIGNE de la dalle dans l'en-tête du panneau
        const colonne = await g.evaluate(() => {
          const vis = (e) => !!e && e.checkVisibility({ visibilityProperty: true, opacityProperty: true });
          const phead = document.querySelector('.panel.left .phead'), don = document.getElementById('donnees'), arbre = don.querySelector('.et-arbre');
          const premier = don.querySelector('.sec[data-sec]'), l = phead.querySelector(':scope > .et-elt > .et-elsel'), n = l && l.querySelector('input.et-elt-nom');
          const rp = document.querySelector('#resultat .et-rp');
          return { titre: !!phead.querySelector('.h3'), hist: !vis(phead.querySelector('[data-historique="annuler"]')) && vis(document.querySelector('.ctool > .et-outils [data-historique="annuler"]')),
            cadenas: vis(l && l.querySelector('button.et-verrou[data-chemin="verrou"][data-valeur="true"]')),
            enTete: !!document.querySelector('#donnees .et-arbre-h'), lignes: document.querySelectorAll('#donnees .et-pt').length,
            compacte: !!arbre && arbre === don.firstElementChild && arbre.matches('.et-arbre-c[data-dalle="0"]'), selecteur: !!document.querySelector('.et-elsel .seg'),
            elselDonnees: !!don.querySelector('.et-elsel'), ligne: !!l && l.dataset.elements === '1' && vis(l.querySelector('.et-elt-liste [data-menu]'))
              && vis(l.querySelector('button.et-elt-b[data-dupliquer-index="0"]')) && !!l.querySelector('button.et-elt-b.danger[data-supprimer="0"]:disabled'),
            nomGauche: don.querySelectorAll('[data-chemin="nom"]').length, nomResultat: !!(rp && rp.querySelector('input, .et-rp-nom')),
            enHaut: !!premier && Math.abs(premier.getBoundingClientRect().top - don.getBoundingClientRect().top) < 2,
            rubs: [...document.querySelectorAll('#donnees .et-arbre .sec[data-sec]')].map((y) => y.dataset.sec + (y.classList.contains('open') ? '*' : '')).join(),
            nom: n ? n.value : null, champ: !!n && n.dataset.chemin === 'nom' && n.dataset.sorte === 'texte' && vis(n),
            titreRp: rp ? (rp.querySelector('b') || {}).textContent : null, dims: rp ? rp.querySelector('span').textContent : null,
            pastille: !!document.querySelector('#donnees .et-arbre .chip, #donnees .et-arbre .pct, #donnees .et-arbre .status, .phead .et-elsel .chip, .phead .et-elsel .pct') };
        });
        verif(`plaques ${cle} : la colonne de gauche compacte — ni « Données », ni « DALLES (1) », ni arborescence, ni champ « nom » dans les données ; la LIGNE de « ${nom} » dans l'en-tête du panneau (la liste, copier ; supprimer éteint), à côté d'Annuler ; les rubriques tout en haut`,
          !colonne.titre && colonne.hist && colonne.cadenas && !colonne.enTete && colonne.lignes === 0 && colonne.compacte && !colonne.selecteur && !colonne.elselDonnees && colonne.ligne
          && colonne.nomGauche === 0 && colonne.enHaut && !colonne.pastille, JSON.stringify(colonne));
        verif(`plaques ${cle} : le NOM « ${nom} » est un champ dans la ligne de l'élément ; la tête des résultats le LIT (un titre, plus un champ), « ${dims} · … » dessous ; quatre rubriques (dl, so, arm, op), la première seule ouverte`,
          colonne.nom === nom && colonne.champ && colonne.titreRp === nom && !colonne.nomResultat && (colonne.dims || '').startsWith(`${dims} · `) && colonne.rubs === 'dl*,so,arm,op',
          JSON.stringify(colonne));
        const lg0 = await ligneElement(g);
        verif(`plaques ${cle} · PC 1440 : la ligne de la dalle tient dans l'en-tête (une rangée — le nom, la liste, puis à droite le cadenas, copier, supprimer —, rien ne déborde ni ne se chevauche, le nom entier) ; replier, annuler et rétablir en haut à gauche du dessin`,
          lg0 && !lg0.fautes.length && lg0.nomEntier && lg0.outils === 'replier,annuler,retablir', JSON.stringify(lg0));
        await g.screenshot({ path: path.join(OUT, `site_plaques_${cle}_colonne.png`) });
        // 2. la LISTE (une seule dalle : elle, cochée, et « Ajouter une dalle ») ; « Copier » : une seconde dalle, ouverte —
        // la liste en montre deux, « 2 » sur son bouton, supprimer s'allume
        const mn = await listeElement(g);
        await g.keyboard.press('Escape');
        await g.waitForTimeout(100);
        const mnFerme = await g.$eval(`${LIGNE} .et-elt-liste .et-mn-l`, (x) => x.hidden);
        await g.click(`${LIGNE} [data-dupliquer-index="0"]`);
        await tranquille();
        await g.waitForTimeout(200);
        const s1 = { liste: await liste(), nom: await nomElt(), rp: await titreRp(), ...(await etatLigne()) };
        const mn2 = await listeElement(g);
        await g.screenshot({ path: path.join(OUT, `site_${cle}_ligne_element.png`) });
        await g.keyboard.press('Escape');
        await g.waitForTimeout(100);
        verif(`plaques ${cle} : la liste s'ouvre dans l'écran (« ${nom} » cochée, « Ajouter une dalle », pas de compte), Échap la referme ; « Copier » ajoute une seconde dalle et l'ouvre — la liste en montre deux (la copie cochée), « 2 » sur son bouton, supprimer s'allume, la tête des résultats suit`,
          mn.vu && mn.ouvert && mn.dedans && mn.touche && mn.items === `${nom}*` && mn.ajouter === 'Ajouter une dalle' && mn.compte === '' && mnFerme
          && s1.liste === `${nom},${nom} (copie)*` && s1.nom === `${nom} (copie)` && s1.rp === `${nom} (copie)` && s1.n === '2' && s1.compte === '2' && s1.supprimer
          && mn2.vu && mn2.dedans && mn2.touche && mn2.items === `${nom},${nom} (copie)*` && mn2.compte === '2', JSON.stringify({ mn, mnFerme, s1, mn2 }));
        // 3. RENOMMER d'un clic dans la ligne de l'élément : la liste, la tête des résultats, la confirmation de « Supprimer »
        // et la note enregistrée (.stab) suivent ; Échap rend l'ancien nom ; un nom vide est refusé
        await g.click(NOM);
        const foc = await g.evaluate((s) => !!document.activeElement && document.activeElement.matches(s), NOM);
        await g.screenshot({ path: path.join(OUT, `site_plaques_${cle}_selecteur.png`) });
        await g.keyboard.press('Control+a');
        await g.keyboard.type('D2');
        await g.keyboard.press('Enter');
        await tranquille();
        await g.waitForTimeout(150);
        const apresNom = { foc, liste: await liste(), nom: await nomElt(), rp: await titreRp(), confirmer: (await etatLigne()).confirmer, mem: await noteMemoire() };
        verif(`plaques ${cle} : un clic sur le nom (ligne de l'élément) y pose le curseur ; « D2 » + Entrée — la liste, la tête des résultats, la confirmation de « Supprimer » et la note enregistrée (.stab) suivent`,
          apresNom.foc && apresNom.liste === 'Dalle 1,D2*' && apresNom.nom === 'D2' && apresNom.rp === 'D2' && apresNom.confirmer.includes('« D2 »') && apresNom.mem
          && apresNom.mem.module === 'dalle' && apresNom.mem.dalles === 'Dalle 1:coulee,D2:coulee', JSON.stringify(apresNom));
        await g.click(NOM);
        await g.keyboard.press('Control+a');
        await g.keyboard.type('Brouillon');
        await g.keyboard.press('Escape');
        await g.waitForTimeout(250);
        const echap = { nom: await nomElt(), rp: await titreRp(), mem: await noteMemoire() };
        await g.click(NOM);
        await g.keyboard.press('Control+a');
        await g.keyboard.press('Backspace');
        await g.keyboard.press('Enter');
        await g.waitForTimeout(300);
        const vide = { nom: await nomElt(), rp: await titreRp(), mem: await noteMemoire(), toast: await lireToast() };
        verif(`plaques ${cle} : Échap rend l'ancien nom (« D2 », rien n'est écrit) ; un nom vide est refusé — « Un nom ne peut pas être vide », l'ancien nom revient, la note le garde`,
          echap.nom === 'D2' && echap.rp === 'D2' && echap.mem.dalles === 'Dalle 1:coulee,D2:coulee' && vide.nom === 'D2' && vide.rp === 'D2' && vide.mem.dalles === 'Dalle 1:coulee,D2:coulee'
          && vide.toast.vu && vide.toast.erreur && /Un nom ne peut pas être vide/.test(vide.toast.texte), JSON.stringify({ echap, vide }));
        // 4. la liste ouvre l'autre dalle ; « Supprimer » (confirmé) retire l'ouverte — une dalle reste, supprimer s'éteint
        await g.click(`${LISTE_ELT} [data-menu]`);
        await g.click(`${LIGNE} .et-elt-liste .et-mn-l [data-activer="0"]`);
        await tranquille();
        await g.waitForTimeout(200);
        const ouverte0 = { liste: await liste(), nom: await nomElt(), rp: await titreRp() };
        let question = '';
        g.once('dialog', (d) => { question = d.message(); d.accept(); });
        await g.click(`${LIGNE} [data-supprimer="0"]`);
        await tranquille();
        await g.waitForTimeout(200);
        const reste = { ...(await etatLigne()), liste: await liste(), nom: await nomElt(), rp: await titreRp(), mem: await noteMemoire(), question };
        verif(`plaques ${cle} : la liste ouvre l'autre dalle (son nom dans la ligne et en tête des résultats) ; « Supprimer » (confirmé : « Supprimer la dalle « Dalle 1 » de la note ? ») retire l'ouverte — « D2 » reste, seule : supprimer s'éteint, le compte disparaît`,
          ouverte0.liste === 'Dalle 1*,D2' && ouverte0.nom === 'Dalle 1' && ouverte0.rp === 'Dalle 1' && reste.question === 'Supprimer la dalle « Dalle 1 » de la note ?'
          && reste.n === '1' && !reste.supprimer && reste.compte === '' && reste.liste === 'D2*' && reste.nom === 'D2' && reste.rp === 'D2' && reste.mem && reste.mem.dalles === 'D2:coulee',
          JSON.stringify({ ouverte0, reste }));
        // 5. les fonctions aux places de la poutre
        const e0 = await g.$eval('#resultat .et-bloc', (x) => ({ e: x.querySelector('.et-bloc-h .e').textContent, inc: x.classList.contains('inc') }));
        verif(`plaques ${cle} : sans effort, le bloc de la section dit « Données incomplètes » (gris), jamais « Conforme »`, e0.e === 'Données incomplètes' && e0.inc, JSON.stringify(e0));
        // un moment saisi dans la carte de la section : le bloc se colore, la bande de l'en-tête le porte (une fois)
        await ouvrirRub('so');
        await saisir('#donnees input[data-chemin="sections/0/My_inf"]', '20');
        const e1 = await g.evaluate(() => ({ e: document.querySelector('#resultat .et-bloc .et-bloc-h .e').textContent,
          ok: document.querySelector('#resultat .et-bloc').classList.contains('ok'),
          bande: [...document.querySelectorAll('#stage .view.on .et-eff span')].map((x) => x.textContent.replace(/\s+/g, '')) }));
        verif(`plaques ${cle} : M_y,inf = 20 saisi — le bloc dit « Conforme » (vert), la bande de l'en-tête porte M_y,inf 20,0 kN·m`,
          e1.e === 'Conforme' && e1.ok && e1.bande.includes('My,inf20,0kN·m'), JSON.stringify(e1));
        // (13/11/2026, la dalle — docs/site/DALLES_FUSION.md § 8.2) l'ÉTAT de la dalle dit par la couleur de son nom (vert :
        // conforme) ; le CADENAS de la ligne la verrouille d'un clic (le nom se lit, la rubrique 1 aussi, le cadenas
        // s'allume) ; « Annuler » du DESSIN défait le verrou ; « Replier » du dessin replie puis déplie les données
        const nomVu = () => g.evaluate((s) => { const n = document.querySelector(`${s} .et-elt-nom`), v = document.querySelector(`${s} .et-verrou`);
          return { classe: n ? [...n.classList].filter((c) => c.startsWith('et-n-')).join() : '', couleur: n ? getComputedStyle(n).color : '', champ: !!(n && n.matches('input')),
            verrou: v ? `${v.dataset.valeur}${v.classList.contains('on') ? '*' : ''}` : '', saisies: document.querySelectorAll('#donnees .sec[data-sec="dl"] input, #donnees .sec[data-sec="dl"] select').length }; }, LIGNE);
        const vert = await g.evaluate(() => { const e = document.createElement('i'); e.style.color = 'var(--att)'; document.body.append(e); const c = getComputedStyle(e).color; e.remove(); return c; });
        const ouvert = await nomVu();
        await g.click(`${LIGNE} .et-verrou`);
        await tranquille();
        await g.waitForTimeout(200);
        const ferme = await nomVu();
        await g.click('.ctool > .et-outils [data-historique="annuler"]');
        await tranquille();
        await g.waitForTimeout(200);
        const defait = await nomVu();
        await g.click('.ctool > .et-outils [data-coll="g"]');
        await g.waitForTimeout(250);
        const replie = await g.evaluate(() => ({ sans: document.querySelector('.bench').classList.contains('sans-g'),
          rubriques: !!document.querySelector('#donnees .sec[data-sec="dl"]') && document.querySelector('#donnees .sec[data-sec="dl"]').checkVisibility() }));
        await g.click('.ctool > .et-outils [data-coll="g"]');
        await g.waitForTimeout(250);
        const deplie = await g.evaluate(() => !document.querySelector('.bench').classList.contains('sans-g'));
        verif(`plaques ${cle} : conforme, le nom de la dalle est VERT ; le cadenas la verrouille (le nom se lit, la rubrique 1 sans saisie, le cadenas allumé) ; « Annuler » du dessin la déverrouille ; « Replier » du dessin replie puis déplie les données`,
          ouvert.classe === 'et-n-ok' && ouvert.couleur === vert && ouvert.champ && ouvert.verrou === 'true' && ouvert.saisies > 0
          && !ferme.champ && ferme.verrou === 'false*' && ferme.saisies === 0 && defait.champ && defait.verrou === 'true' && defait.saisies > 0
          && replie.sans && !replie.rubriques && deplie, JSON.stringify({ ouvert, ferme, defait, replie, deplie, vert }));
        // (13/11/2026, § 8.3) le TABLEAU des sollicitations : un champ à 0 se VIDE quand on y entre (« 0 » en gris) — on tape
        // directement ; quitté sans rien taper, il reprend sa valeur et RIEN n'est envoyé (le même champ, pas de nouveau calcul)
        await ouvrirRub('so');
        const MX = '#donnees input[data-chemin="sections/0/Mx_inf"]', MY = '#donnees input[data-chemin="sections/0/My_inf"]';
        await g.click(MX);
        const z0 = await g.evaluate((s) => { const e = document.querySelector(s); return { v: e.value, ph: e.placeholder, foc: document.activeElement === e }; }, MX);
        await g.keyboard.type('15');
        await g.keyboard.press('Enter');
        await tranquille();
        await g.waitForTimeout(200);
        const z1 = { v: await g.inputValue(MX) };
        await g.click(MY);
        const z2 = await g.evaluate((s) => { const e = document.querySelector(s); window.__champ = e; return { v: e.value, ph: e.placeholder }; }, MY);
        await g.evaluate(() => document.activeElement.blur());
        await g.waitForTimeout(600);
        const z3 = await g.evaluate(() => ({ v: window.__champ.value, ph: window.__champ.placeholder, meme: window.__champ.isConnected,
          erreur: !!document.querySelector('#donnees .field.erreur') }));
        const tab = await g.evaluate(() => { const t = document.querySelector('#donnees .et-sec[data-section="0"] .et-mom4'); if (!t) return null;
          const v = (e) => !!e && e.checkVisibility(); const r = (e) => e.getBoundingClientRect();
          const champs = [...t.querySelectorAll('input')].map((e) => ({ c: e.dataset.chemin.split('/').pop(), l: Math.round(r(e).left), t: Math.round(r(e).top), lu: e.scrollWidth <= e.clientWidth + 1 }));
          const vv = r(t.querySelector('.et-v')), x = r(t.querySelector('input[data-chemin$="/Mx_inf"]')), y = r(t.querySelector('input[data-chemin$="/My_inf"]'));
          return { titres: [...t.querySelectorAll('.h')].filter(v).map((e) => e.textContent.trim()).join(' | '), lus: champs.every((c) => c.lu),
            lignes: x.top < y.top && Math.abs(vv.top + vv.height / 2 - (x.top + y.bottom) / 2) < 6, champs }; });
        verif(`plaques ${cle} : les sollicitations en TABLEAU (M⁺ · inf. tendue | M⁻ · sup. tendue | V ; X puis Y ; V centré sur les deux lignes, chaque valeur lisible) ; un champ à 0 se vide au clic (« 0 » en gris), « 15 » s'y tape directement ; un champ quitté sans rien taper reprend sa valeur, sans calcul ni erreur`,
          tab && tab.titres === 'M+ · inf. tendue | M− · sup. tendue | V' && tab.lus && tab.lignes
          && z0.v === '' && z0.ph === '0' && z0.foc && z1.v === '15' && z2.v === '' && z2.ph === '20'
          && z3.v === '20' && z3.ph === '' && z3.meme && !z3.erreur, JSON.stringify({ tab, z0, z1, z2, z3 }));
        // (13/11/2026, § 8.4) les ESPACEMENTS admis : une puce par espacement dans les options ; un appui sur une puce ALLUMÉE
        // l'éteint (data-bascule : js/etabli.js l'envoie quand même — un segment allumé, lui, ne renvoie rien), un second la
        // rallume ; la note les garde
        await ouvrirRub('op');
        const PUCE = '#donnees .et-esp button[data-chemin="espacements"][data-valeur="125"]';
        const puce = async () => g.evaluate((s) => { const b = document.querySelector(s); const id = new URLSearchParams(location.search).get('note');
          const n = JSON.parse(localStorage.getItem('stab.notes.v1') || '{}')[id];
          return { on: !!b && b.classList.contains('on'), vu: !!b && b.checkVisibility(), note: n && n.etat && (n.etat.espacements || []).join() }; }, PUCE);
        const p0 = await puce();
        await g.click(PUCE);
        await tranquille();
        await g.waitForTimeout(200);
        const p1 = await puce();
        await g.click(PUCE);
        await tranquille();
        await g.waitForTimeout(200);
        const p2 = await puce();
        verif(`plaques ${cle} : les espacements admis — la puce « 12,5 » allumée ; un appui l'éteint (la note ne l'admet plus), un second la rallume`,
          p0.vu && p0.on && !p1.on && p1.note === '100,150,200,250' && p2.on && p2.note === '100,125,150,200,250', JSON.stringify({ p0, p1, p2 }));
        // UN endroit pour modifier les armatures (le propriétaire, 13/11/2026) : le résultat NOMME la nappe de chaque face,
        // sans bouton ni étoile ; le sélecteur s'ouvre depuis la rubrique « Armatures » (le bouton de la nappe) — le
        // contrôle commun des modules (« #resultat .prof[data-pk] ») ne le trouve plus pour les dalles : il est ici
        const res1 = await g.evaluate(() => ({ boutons: document.querySelectorAll('#resultat .prof[data-pk], #resultat button[data-pk]').length,
          etoiles: document.querySelectorAll('#resultat .leger').length,
          nappes: [...document.querySelectorAll('#resultat .et-bloc[data-section="0"] .el .prof > span')].map((x) => x.textContent.trim()).filter(Boolean).length,
          nonVerifie: [...document.querySelectorAll('#resultat .pbody > .hint')].map((x) => x.textContent.trim()) }));
        await ouvrirRub('arm');
        // (13/11/2026) ce que l'œil lit dans « Armatures » : la désignation du treillis en entier (elle se lisait « 10/10/10… »),
        // le type et le Ø d'un renfort aussi (« n bar… », « Ø… » au téléphone) — le texte de chaque menu tient dans sa case
        const menusLus = await g.evaluate(() => {
          const c = document.createElement('canvas').getContext('2d');
          return [...document.querySelectorAll('#donnees .et-arm.on .et-nap select')].filter((x) => x.checkVisibility()).map((x) => {
            const st = getComputedStyle(x); c.font = `${st.fontWeight} ${st.fontSize} ${st.fontFamily}`;
            const t = x.options[x.selectedIndex].text, besoin = c.measureText(t).width + parseFloat(st.paddingLeft) + parseFloat(st.paddingRight);
            return { t, ok: x.clientWidth >= besoin - 1, l: Math.round(x.clientWidth), b: Math.round(besoin) };
          });
        });
        verif(`plaques ${cle} : dans « Armatures », le texte de chaque menu se lit en entier (la désignation du treillis, le type et le Ø des couches)`,
          menusLus.length >= 2 && menusLus.every((x) => x.ok), JSON.stringify(menusLus.filter((x) => !x.ok).concat(menusLus.slice(0, 2))));
        const prop = g.locator('#donnees .et-arm[data-section="0"] .et-prop[data-pk="inf_y-0"]');
        const propVu = (await prop.count()) === 1 && await prop.evaluate((x) => x.checkVisibility({ visibilityProperty: true, opacityProperty: true }));
        if (propVu) await prop.click();
        await g.waitForSelector('.flyout.on.picker .pk-row', { timeout: 60000 }).catch(() => {});
        const pick = await g.evaluate(() => ({ vu: !!document.querySelector('.flyout.on.picker'),
          lignes: [...document.querySelectorAll('.flyout.on.picker .pk-row')].filter((e) => e.checkVisibility()).length }));
        await g.keyboard.press('Escape');
        await g.waitForTimeout(150);
        verif(`plaques ${cle} : le résultat nomme la nappe de chaque face (4) sans la proposer (ni bouton, ni étoile) et dit en une phrase ce qui n'est pas vérifié ; le sélecteur s'ouvre depuis « Armatures »`,
          res1.boutons === 0 && res1.etoiles === 0 && res1.nappes === 4 && res1.nonVerifie.length === 1 && /^Non vérifié(e)?s : /.test(res1.nonVerifie[0])
          && propVu && pick.vu && pick.lignes > 0, JSON.stringify({ res1, propVu, pick }));
        // le DESSIN → les données : un clic sur la couche de base de la nappe inférieure Y
        await g.keyboard.press('Escape');
        const k0 = 's0.inf_y-0';
        const pt = await g.$eval(`#stage .view.on [data-sel="${k0}"]`, (x) => {
          const q = (x.querySelector('circle, line, path, rect') || x).getBoundingClientRect();
          return { x: q.left + q.width / 2, y: q.top + q.height / 2 };
        });
        await g.mouse.click(pt.x, pt.y);
        await g.waitForTimeout(300);
        const vu = await g.evaluate((k) => {
          const v = (e) => !!e && e.checkVisibility({ visibilityProperty: true, opacityProperty: true });
          const p = document.querySelector(`#donnees [data-cible="${k}"]`);
          return { arm: document.querySelector('#donnees .sec[data-sec="arm"]').classList.contains('open'), cible: !!p && p.classList.contains('et-cible'),
            det: v(p && p.querySelector('.et-det')), sel: [...new Set([...document.querySelectorAll('#stage .view.on [data-sel].et-sel')].map((x) => x.dataset.sel))] };
        }, k0);
        verif(`plaques ${cle} : un clic sur une couche du dessin ouvre « Armatures » et y déplie SA ligne (axe, section au mètre) ; la pièce s'éclaire`,
          vu.arm && vu.cible && vu.det && vu.sel.join() === k0, JSON.stringify(vu));
        await g.screenshot({ path: path.join(OUT, `site_plaques_${cle}_couche.png`) });
        // « ↺ » : l'axe saisi revient à l'automatique d'un clic
        const axe = 'sections/0/faces/inf_y/couches/0/dist';
        await saisir(`#donnees input[data-chemin="${axe}"]`, '5');
        const raz = await g.$(`#donnees .et-raz[data-chemin="${axe}"]`);
        const razVu = !!raz && await raz.evaluate((x) => x.checkVisibility({ visibilityProperty: true, opacityProperty: true }));
        if (raz) { await raz.click(); await tranquille(); await g.waitForTimeout(150); }
        const apres = await g.evaluate((a) => ({ v: document.querySelector(`#donnees input[data-chemin="${a}"]`)?.value,
          ph: document.querySelector(`#donnees input[data-chemin="${a}"]`)?.placeholder, raz: !!document.querySelector(`#donnees .et-raz[data-chemin="${a}"]`) }), axe);
        verif(`plaques ${cle} : un axe saisi (5 cm) montre « ↺ » ; un clic le rend à l'automatique (champ vide, « auto · … »)`,
          razVu && apres.v === '' && /^auto · /.test(apres.ph || '') && !apres.raz, JSON.stringify({ razVu, apres }));
        // (DAL5c, 13/11/2026) les FLÈCHES de l'axe : la couche choisie (la base Y, ses fils porteurs) monte d'un pas — dans les
        // données (▲ collée au champ), puis sur le DESSIN (la barre de la couche choisie : son repère, son axe, ▲ ▼ ↺) ; un
        // pas qui la ferait entrer dans l'enrobage est refusé, le message le dit et rien ne bouge. Ce que l'œil voit : les
        // flèches et la barre visibles, à leur taille ; les points de la couche montés de 5 mm sur la coupe
        const lireAxe = () => g.evaluate((a) => { const e = document.querySelector(`#donnees input[data-chemin="${a}"]`); return { v: e && e.value, ph: e && e.placeholder }; }, axe);
        const cyBase = () => g.evaluate(() => { const c = document.querySelector('#stage .view.on [data-sel="s0.inf_y-0"] circle'); return c ? +c.getAttribute('cy') : null; });
        const fl = await g.evaluate(() => [...document.querySelectorAll('#donnees [data-cible="s0.inf_y-0"] .et-fl button')].map((x) => {
          const q = x.getBoundingClientRect(); return { vu: x.checkVisibility({ visibilityProperty: true, opacityProperty: true }), l: Math.round(q.width), h: Math.round(q.height), t: x.title }; }));
        const cy0 = await cyBase();
        await g.click('#donnees [data-cible="s0.inf_y-0"] .et-fl-h');
        await tranquille();
        await g.waitForTimeout(150);
        const a1 = await lireAxe();
        const cy1 = await cyBase();
        const barre = await g.evaluate(() => { const e = document.querySelector('.et-bp'); const bs = e ? [...e.querySelectorAll('button')] : [];
          return { vu: !!e && !e.hidden && e.checkVisibility(), t: e ? e.textContent.replace(/\s+/g, ' ').trim() : '', bs: bs.map((x) => Math.round(x.getBoundingClientRect().width)) }; });
        await g.screenshot({ path: path.join(OUT, `site_plaques_${cle}_fleches.png`) });
        await g.click('.et-bp .et-bp-b');
        await tranquille();
        await g.waitForTimeout(150);
        const a2 = await lireAxe();
        await g.click('.et-bp .et-bp-b');
        await tranquille();
        await g.waitForTimeout(250);
        const a3 = await lireAxe();
        const refus = await g.evaluate(() => { const x = document.getElementById('toast'); return { vu: !!x && !x.hidden && x.checkVisibility(), t: x ? x.textContent : '', erreur: !!x && x.classList.contains('erreur') }; });
        verif(`plaques ${cle} : DAL5c — les flèches de l'axe (▲ « Monter la couche de 0,5 cm », ▼ « Descendre… ») visibles dans la ligne dépliée ; ▲ monte les fils Y à 4 cm (le champ dit « 4 », la coupe les montre 5 mm plus haut) ; la barre de la couche choisie, sur le dessin, dit « B · inf. Y » et « axe 4 cm » ; son ▼ les ramène à l'automatique (champ vide), un second ▼ est refusé — le message « Impossible de descendre les fils Y du treillis… enrobage », en rouge, et rien ne bouge`,
          fl.length === 2 && fl.every((x) => x.vu && x.l >= 20 && x.h >= 12) && fl[0].t === 'Monter la couche de 0,5 cm' && fl[1].t === 'Descendre la couche de 0,5 cm'
          && a1.v === '4' && cy0 !== null && cy1 !== null && Math.abs((cy0 - cy1) - 5) < 0.06
          && barre.vu && /^B · inf\. Y ?axe 4 cm/.test(barre.t) && barre.bs.length === 3 && barre.bs.every((l) => l >= 30)
          && a2.v === '' && /^auto · 3,5/.test(a2.ph || '') && a3.v === '' && refus.vu && refus.erreur
          && /^Impossible de descendre les fils Y du treillis de 0,5 cm : la couche entrerait dans l'enrobage/.test(refus.t),
          JSON.stringify({ fl, a1, cy0, cy1, barre, a2, a3, refus }));
        await g.keyboard.press('Escape');
        await g.waitForTimeout(150);
        // la section courante : une seconde section ; du PLAN de A au plan de B, le bloc de B seul à droite
        await ouvrirRub('so');
        await g.click('#donnees .et-add[data-chemin="sections/+"]');
        await tranquille();
        await g.waitForTimeout(200);
        await g.click('#vues [data-vue="p0"]');
        await g.waitForTimeout(150);
        await ouvrirRub('arm');
        await g.click('#donnees .et-secsel [data-section-courante="1"]');
        await g.waitForTimeout(250);
        const sB = await sync();
        await g.click('#donnees .et-secsel [data-section-courante="0"]');
        await g.waitForTimeout(250);
        const sA = await sync();
        verif(`plaques ${cle} : la section B choisie depuis le plan de A : le plan de B, son bloc seul, ses armatures ; puis retour au plan de A`,
          sB.vue === 'p1' && sB.blocs.join() === '1' && sB.arm === '1' && sA.vue === 'p0' && sA.blocs.join() === '0' && sA.arm === '0', JSON.stringify({ sB, sA }));
        await g.click('#vues [data-vue="toutes"]');
        await g.waitForTimeout(200);
        const st = await sync();
        verif(`plaques ${cle} : la vue « Toutes » montre les blocs des deux sections`, st.vue === 'toutes' && st.blocs.join() === '0,1', JSON.stringify(st));
        await g.screenshot({ path: path.join(OUT, `site_plaques_${cle}_toutes.png`) });
        // 6. le TYPE « Prédalle » (rubrique 1 ; « Dalle pleine » · « Prédalle », libellés du 13/11/2026) : h_p
        // apparaît, le complément coulé se lit, l'état le porte
        await ouvrirRub('dl');
        await g.click('#donnees button[data-chemin="type"][data-valeur="predalle"]');
        await tranquille();
        await g.waitForTimeout(200);
        const pre = await g.evaluate(() => { const vis = (e) => !!e && e.checkVisibility({ visibilityProperty: true, opacityProperty: true });
          const h = document.querySelector('#donnees input[data-chemin="h_pre"]'), on = document.querySelector('#donnees button.on[data-chemin="type"]');
          const rub = document.querySelector('#donnees .sec[data-sec="dl"]');
          return { on: on && on.dataset.valeur, h: vis(h), hv: h && h.value, complement: (rub.querySelector('.dl-ro') || {}).textContent || '', coule: /coul/i.test(rub.textContent),
            libelles: [...document.querySelectorAll('#donnees button[data-chemin="type"]')].map((x) => x.textContent.trim()).join(' | ') }; });
        const memPre = await noteMemoire();
        verif(`plaques ${cle} : les deux types s'appellent « Dalle pleine » et « Prédalle » (13/11/2026) ; le second fait apparaître h_p (h_pre, 6 cm par défaut) et le complément coulé (h − h_p = 14 cm) ; la note le porte (type prédalle)`,
          pre.libelles === 'Dalle pleine | Prédalle' && pre.on === 'predalle' && pre.h && pre.hv === '6' && /14\s*cm/.test(pre.complement) && memPre && memPre.dalles === 'D2:predalle:6',
          JSON.stringify({ pre, memPre }));
        await g.screenshot({ path: path.join(OUT, `site_plaques_${cle}_predalle.png`) });
        await g.click('#donnees button[data-chemin="type"][data-valeur="coulee"]');
        await tranquille();
        await g.waitForTimeout(200);
        verif(`plaques ${cle} : retour à « Dalle pleine » : h_p disparaît, la note aussi l'oublie`,
          !(await g.$('#donnees input[data-chemin="h_pre"]')) && ((await noteMemoire()) || {}).dalles === 'D2:coulee', JSON.stringify(await noteMemoire()));
        // 7. au téléphone (R1 : la fonction aux trois formats) : la ligne de l'élément en tête de l'onglet Données, chaque
        // bouton à 44 px au doigt (40 avant le 10/11/2026) ; la liste s'ouvre dans l'écran ; un appui sur le nom y pose le curseur sans quitter
        // l'onglet (16 px : pas d'agrandissement) ; « D3 » + Entrée renomme — la note et la tête des résultats suivent
        // (la même note : le stockage du navigateur du PC est repris)
        const ct = await b.newContext({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 2, isMobile: true, hasTouch: true, storageState: await c.storageState() });
        const t = await ct.newPage();
        t.erreurs = [];
        t.on('pageerror', (e) => t.erreurs.push(e.message));
        await pretEcran(t, { apres: await ouvrir(t, g.url()) });
        await t.waitForFunction(() => !document.querySelector('.calcule.on'), null, { timeout: 60000 });
        const lgTel = await ligneElement(t, 44);
        const mnTel = await listeElement(t, true);
        await t.tap(`${LISTE_ELT} [data-menu]`);
        await t.waitForTimeout(150);
        await t.tap(NOM);
        await t.waitForTimeout(250);
        const tel = await t.evaluate((s) => { const a = document.activeElement, r = a && a.getBoundingClientRect();
          return { onglet: document.querySelector('.bench').dataset.tab, champ: !!a && a.matches(s), vu: !!a && a.checkVisibility() && r.top >= 0 && r.bottom <= innerHeight,
            taille: a ? Math.round(r.height) : 0, police: a ? parseFloat(getComputedStyle(a).fontSize) : 0 }; }, NOM);
        await t.screenshot({ path: path.join(OUT, `site_plaques_${cle}_tel_renommer.png`) });
        await t.keyboard.press('Control+a');
        await t.keyboard.type('D3');
        await t.keyboard.press('Enter');
        await t.waitForFunction(() => !document.querySelector('.calcule.on'), null, { timeout: 60000 });
        await t.waitForTimeout(200);
        const telNom = await t.evaluate((s) => { const id = new URLSearchParams(location.search).get('note'), n = JSON.parse(localStorage.getItem('stab.notes.v1') || '{}')[id];
          return { champ: document.querySelector(s).value, rp: document.querySelector('#resultat .et-rp b').textContent, note: n && n.etat.dalles.map((d) => d.nom).join() }; }, NOM);
        verif(`plaques ${cle} · téléphone : la ligne de l'élément tient dans l'en-tête des données, chaque bouton à 44 px au doigt ; la liste s'ouvre dans l'écran ; un appui sur le nom y pose le curseur sans quitter l'onglet (16 px) ; « D3 » + Entrée renomme (la note, la tête des résultats)`,
          lgTel && !lgTel.fautes.length && mnTel.vu && mnTel.dedans && mnTel.touche && mnTel.items === 'D2*' && tel.onglet === 'donnees' && tel.champ && tel.vu && tel.taille >= 44 && tel.police >= 16
          && telNom.champ === 'D3' && telNom.rp === 'D3' && telNom.note === 'D3', JSON.stringify({ lgTel, mnTel, tel, telNom }));
        // (DAL5c) au téléphone, la couche choisie sur le DESSIN se règle sans quitter l'onglet : la barre de la couche, ses
        // boutons à 44 px ; dans les données, les flèches côte à côte, 44 px chacune, à la hauteur du champ
        await t.tap('.mtabs [data-onglet="dessin"]');
        await t.waitForTimeout(300);
        await t.tap('#vues [data-vue="c0"]').catch(() => {});
        await t.waitForTimeout(300);
        const ptT = await t.$eval('#stage .view.on [data-sel="s0.inf_y-0"] circle', (x) => { const q = x.getBoundingClientRect(); return { x: q.left + q.width / 2, y: q.top + q.height / 2 }; });
        await t.touchscreen.tap(ptT.x, ptT.y);
        await t.waitForTimeout(400);
        const bT = await t.evaluate(() => { const e = document.querySelector('.et-bp'); const bs = e ? [...e.querySelectorAll('button')].map((x) => { const q = x.getBoundingClientRect(); return [Math.round(q.width), Math.round(q.height)]; }) : [];
          return { vu: !!e && !e.hidden && e.checkVisibility(), t: e ? e.textContent.replace(/\s+/g, ' ').trim() : '', bs, onglet: document.querySelector('.bench').dataset.tab }; });
        await t.tap('.et-bp .et-bp-h');
        await t.waitForFunction(() => !document.querySelector('.calcule.on'), null, { timeout: 60000 });
        await t.waitForTimeout(250);
        const bT2 = await t.evaluate(() => ((document.querySelector('.et-bp') || {}).textContent || '').replace(/\s+/g, ' ').trim());
        await t.screenshot({ path: path.join(OUT, `site_plaques_${cle}_tel_barre.png`) });
        await t.tap('.et-bp .et-bp-b');
        await t.waitForFunction(() => !document.querySelector('.calcule.on'), null, { timeout: 60000 });
        await t.waitForTimeout(250);
        await t.tap('.mtabs [data-onglet="donnees"]');
        await t.waitForTimeout(300);
        const flT = await t.evaluate(() => [...document.querySelectorAll('#donnees [data-cible="s0.inf_y-0"] .et-fl button')].map((x) => { const q = x.getBoundingClientRect(); return [Math.round(q.width), Math.round(q.height), x.checkVisibility()]; }));
        verif(`plaques ${cle} · téléphone : DAL5c — un appui sur la couche du dessin montre sa barre, dans l'onglet Dessin (« B · inf. Y · axe 3,5 cm · auto », boutons à 44 px) ; son ▲ monte la couche (« axe 4 cm »), son ▼ la rend à l'automatique ; dans les données, les flèches côte à côte, 44 × 44 px`,
          bT.vu && bT.onglet === 'dessin' && /^B · inf\. Y ?axe 3,5 cm · auto/.test(bT.t) && bT.bs.length === 2 && bT.bs.every(([l, h]) => l >= 44 && h >= 44)
          && /axe 4 cm/.test(bT2) && flT.length === 2 && flT.every(([l, h, v]) => v && l >= 44 && h >= 44), JSON.stringify({ bT, bT2, flT }));
        verif(`plaques ${cle} · téléphone : aucune erreur JavaScript`, !t.erreurs.length, t.erreurs.join(' | ').slice(0, 300));
        await ct.close();
      }
      verif(`plaques ${cle} : aucune erreur JavaScript`, !g.erreurs.length, g.erreurs.join(' | ').slice(0, 300));
    } catch (x) {
      verif(`plaques ${cle} : le parcours va au bout`, false, String(x.message).split('\n').slice(0, 3).join(' | '));
      await g.screenshot({ path: path.join(OUT, `site_plaques_${cle}_echec.png`) }).catch(() => {});
    }
    await c.close();
  }

  // ---------------------------------------------------------------- les NAPPES toujours posées l'une sur l'autre
  // Décision de l'ingénieur du 09/11/2026 (docs/site/DALLES_FUSION.md § 4.3, révision NAP) : plus d'option « Nappes
  // empilées » ; une note d'avant dont les chiffres changent le dit UNE fois, à l'ouverture (un avis sous le nom, en tête
  // du résultat : pas une erreur rouge) ; un RENFORT de la direction secondaire se pose sur sa nappe (S3) : la coupe le
  // montre dans le lit de sa base, au-dessus des barres principales. PC 1440, puis téléphone 390 (la même note : l'avis
  // dans l'onglet Résultat d'une autre note d'avant, la coupe dans l'onglet Dessin). Puis S5 : un renfort principal plus
  // épais que sa base porte la nappe secondaire (PC, puis téléphone). Ce que l'œil voit : visibilité et positions lues à
  // l'écran.
  //   filtre « nappes » ; aussi joué par « plaques » et « module:dalle ».
  if (!FILTRE || ['nappes', 'plaques', 'module:dalle'].includes(FILTRE)) {
    const c = await b.newContext({ viewport: { width: 1440, height: 900 } });
    const g = await c.newPage();
    g.erreurs = [];
    g.on('pageerror', (e) => g.erreurs.push(e.message));
    g.on('console', (m) => { if (m.type() === 'error') g.erreurs.push(m.text().slice(0, 300)); });
    const pretN = (pg, o) => pretEcran(pg, o);
    const calmeN = async (pg) => { await pg.waitForFunction(() => !document.querySelector('.calcule.on'), null, { timeout: 60000 }); await pg.waitForTimeout(200); };
    // l'avis en tête du résultat (juste après le nom) : vu, son texte, un avis (pas « grave »), sa hauteur à l'écran
    const lireAvis = (pg) => pg.evaluate(() => { const m = document.querySelector('#resultat .pbody > .et-rp + .msg');
      return { vu: !!m && m.checkVisibility({ visibilityProperty: true, opacityProperty: true }), texte: m ? m.textContent : '', grave: !!m && m.classList.contains('grave'),
        h: m ? Math.round(m.getBoundingClientRect().height) : 0 }; });
    const semer = (pg, id, nom) => pg.evaluate(([i, n]) => { const k = 'stab.notes.v1', notes = JSON.parse(localStorage.getItem(k) || '{}'), t = Date.now() + 60000;
      notes[i] = { id: i, module: 'dalle', nom: n, chantier: 'Réalex', dossier: '', indice: 'A', cree: t, modifie: t,
        etat: { version: 2, dalles: [{ nom: 'Ancienne D1', empilement: false }], actif: 0 }, resume: null, vignette: '' };
      localStorage.setItem(k, JSON.stringify(notes)); }, [id, nom]);
    const memoireN = (pg, id) => pg.evaluate((i) => { const n = JSON.parse(localStorage.getItem('stab.notes.v1') || '{}')[i];
      return n ? { version: n.etat.version, cle: n.etat.dalles.some((d) => 'empilement' in d), avis: 'avis_ouverture' in n.etat } : null; }, id);
    // (lot 3, 13/11/2026 : l'avis de la règle de position — le harnais suit la phrase ; c'était celui du 09/11/2026)
    const AVIS = /^Note d'avant le 13\/11\/2026 : les armatures sont désormais placées selon la règle du bureau — dessinées à leur position réelle, calculées avec un jeu de pose \(1 cm au moins\) et un arrondi au 0,5 cm \(Options\) ; les deux directions posées l'une sur l'autre, un treillis soudé tel qu'il est\. As,req peut différer de l'ancienne note\.$/;
    try {
      await ouvrir(g, `${BASE}/index.html`);
      await semer(g, 'ancienne-dalle', 'Ancienne note dalle');
      await pretN(g, { apres: await ouvrir(g, `${BASE}/dalle?note=ancienne-dalle`) });
      await calmeN(g);
      const a1 = await lireAvis(g);
      const m1 = await memoireN(g, 'ancienne-dalle');
      const sansCase = await g.evaluate(() => !document.querySelector('[data-chemin="empilement"]') && !/Nappes empilées/.test(document.getElementById('donnees').textContent));
      verif('nappes · PC : une note d\'avant (nappes au même niveau) s\'ouvre avec l\'avis « Note d\'avant le 13/11/2026 … » sous le nom, en tête du résultat — visible, un avis (pas une erreur rouge) ; enregistrée en version 5 (la règle de position, 13/11/2026), sans la clé « empilement » ni l\'avis ; aucune case « Nappes empilées »',
        a1.vu && AVIS.test(a1.texte) && !a1.grave && a1.h >= 16 && m1 && m1.version === 5 && !m1.cle && !m1.avis && sansCase, JSON.stringify({ a1, m1, sansCase }));
      await g.screenshot({ path: path.join(OUT, 'site_nappes_avis_pc.png') });
      verif('nappes · PC : le résultat se voit à l\'ouverture — l\'avis n\'y est pas répété dans le message de la page', !(await g.isVisible('#et-alerte')));
      await g.reload();
      await pretN(g);
      await calmeN(g);
      const a2 = await lireAvis(g);
      verif('nappes · PC : rouverte telle qu\'enregistrée, la note ne redit pas l\'avis (une fois, à l\'ouverture)', !a2.vu && !a2.texte, JSON.stringify(a2));
      // S3 : « + Renfort » en inf. X (la direction secondaire) — la coupe ⊥ Y le dessine dans le lit de la base X, posé sur la base Y
      if (!(await g.$eval('#donnees .sec[data-sec="arm"]', (x) => x.classList.contains('open')))) await g.click('#donnees .sec[data-sec="arm"] > .sechd');
      await g.waitForTimeout(150);
      await g.$eval('#donnees .et-add[data-chemin="sections/0/faces/inf_x/couches/+"]', (x) => x.click());
      await calmeN(g);
      await g.click('#vues [data-vue="c0"]');
      await g.waitForTimeout(250);
      const geo = await g.evaluate(() => {
        const v = document.querySelector('#stage .view.on');
        const vis = (e) => !!e && e.checkVisibility({ visibilityProperty: true, opacityProperty: true });
        const cy = (sel, tag) => { const e = v.querySelector(`[data-sel="${sel}"] ${tag}`); if (!vis(e)) return null; const r = e.getBoundingClientRect(); return r.top + r.height / 2; };
        const leg = [...v.querySelectorAll('text')].find((t) => /X · 3 Ø12 · axe à 46 · sur la base Y/.test(t.textContent));
        const ph = document.querySelector('#donnees input[data-chemin="sections/0/faces/inf_x/couches/1/dist"]');
        return { y: cy('s0.inf_y-0', 'circle'), baseX: cy('s0.inf_x-0', 'line'), renfort: cy('s0.inf_x-1', 'line'), legende: vis(leg), place: ph && ph.placeholder };
      });
      const rapport = geo.y && geo.baseX && geo.renfort ? (geo.y - geo.renfort) / (geo.y - geo.baseX) : 0;
      // (lot 3, la règle de position : le dessin montre les positions RÉELLES — le renfort Ø12 posé sur les fils Y, 4,0 + 0,6 = 46 mm,
      //  la base X à 45, les fils Y à 35 : le rapport 11 / 10 = 1,1 ; c'était 15 / 10 = 1,5, à l'axe arrondi de l'ancienne règle —
      //  le harnais suit)
      verif('nappes · PC : S3 — le renfort 3 Ø12 ajouté en inf. X est dessiné AU-DESSUS des barres Y, dans le lit de la base X (posé à 46 mm contre 45 et 35 : écarts à la base Y dans le rapport 11 / 10 = 1,1 ; au niveau de la base Y, comme avant S3, il serait de 0,1) ; sa légende « axe à 46 · sur la base Y » se lit ; son champ dit « auto · 5 »',
        Math.abs(rapport - 1.1) < 0.05 && geo.renfort < geo.baseX && geo.legende && geo.place === 'auto · 4,6', JSON.stringify({ ...geo, rapport }));
      await g.screenshot({ path: path.join(OUT, 'site_nappes_s3_pc.png') });
      // au téléphone (R1 : le même composant) — la coupe dans l'onglet Dessin ; l'avis d'une AUTRE note d'avant dans l'onglet Résultat
      const ct = await b.newContext({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 2, isMobile: true, hasTouch: true, storageState: await c.storageState() });
      const t = await ct.newPage();
      t.erreurs = [];
      t.on('pageerror', (e) => t.erreurs.push(e.message));
      await pretN(t, { apres: await ouvrir(t, g.url()) });
      await calmeN(t);
      await t.tap('.mtabs [data-onglet="dessin"]');
      await t.waitForTimeout(250);
      await t.tap('#vues [data-vue="c0"]').catch(() => {});
      await t.waitForTimeout(300);
      const geoT = await t.evaluate(() => {
        const v = document.querySelector('#stage .view.on');
        const vis = (e) => !!e && e.checkVisibility({ visibilityProperty: true, opacityProperty: true });
        const cy = (sel, tag) => { const e = v && v.querySelector(`[data-sel="${sel}"] ${tag}`); if (!vis(e)) return null; const r = e.getBoundingClientRect(); return r.top + r.height / 2; };
        return { y: cy('s0.inf_y-0', 'circle'), baseX: cy('s0.inf_x-0', 'line'), renfort: cy('s0.inf_x-1', 'line') };
      });
      const rapportT = geoT.y && geoT.baseX && geoT.renfort ? (geoT.y - geoT.renfort) / (geoT.y - geoT.baseX) : 0;
      await t.screenshot({ path: path.join(OUT, 'site_nappes_s3_tel.png') });
      verif('nappes · téléphone : la même coupe, le renfort secondaire dans le lit de la base X, au-dessus des barres Y (rapport 1,1)',
        Math.abs(rapportT - 1.1) < 0.08 && geoT.renfort < geoT.baseX, JSON.stringify({ ...geoT, rapportT }));
      await ouvrir(t, `${BASE}/index.html`);
      await semer(t, 'ancienne-dalle-tel', 'Ancienne note téléphone');
      await pretN(t, { apres: await ouvrir(t, `${BASE}/dalle?note=ancienne-dalle-tel`) });
      await calmeN(t);
      // (petits chantiers, 10/11/2026) le téléphone s'ouvre sur l'onglet Données : l'avis s'y lit DÈS L'OUVERTURE, dans le
      // message de la page (#et-alerte, le composant des trois formats), le même texte qu'en tête du résultat — avant,
      // seulement dans l'onglet Résultat, qu'on n'ouvre pas forcément
      const aO = await t.evaluate(() => {
        const al = document.getElementById('et-alerte'), r = al.getBoundingClientRect();
        const x = document.elementFromPoint(r.left + r.width / 2, r.top + 12);
        return { onglet: document.querySelector('.bench').dataset.tab, vu: al.checkVisibility({ visibilityProperty: true, opacityProperty: true }),
          texte: al.querySelector('.et-alerte-txt').textContent, info: al.classList.contains('et-info'), dessus: !!x && al.contains(x),
          dedans: r.left >= 0 && r.top >= 0 && r.right <= innerWidth && r.bottom <= innerHeight, resultat: document.getElementById('resultat').checkVisibility() };
      });
      await t.screenshot({ path: path.join(OUT, 'site_nappes_avis_tel_ouverture.png') });
      verif('nappes · téléphone : à l\'ouverture (onglet Données, le résultat caché), l\'avis d\'une note d\'avant se lit dans le message de la page — visible, dans l\'écran, au-dessus de tout, un avis (pas un échec)',
        aO.onglet === 'donnees' && !aO.resultat && aO.vu && aO.dedans && aO.dessus && aO.info && AVIS.test(aO.texte), JSON.stringify(aO));
      await t.click('#et-alerte [data-fermer-alerte]');
      // (petits chantiers, 10/11/2026) une note dont le nom dépasse 60 caractères : elle s'ouvre (avant : refusée tout
      // entière), le nom coupé, et le même message le dit dès l'ouverture
      {
        const ctl = await b.newContext({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 2, isMobile: true, hasTouch: true });
        const tl = await ctl.newPage();
        tl.erreurs = [];
        tl.on('pageerror', (e) => tl.erreurs.push(e.message));
        await ouvrir(tl, `${BASE}/index.html`);
        const LONG = 'Dalle du plancher haut du rez-de-chaussée, travée centrale entre les files B et C';
        await tl.evaluate((n) => { const t0 = Date.now(); localStorage.setItem('stab.notes.v1', JSON.stringify({ 'dalle-nom-long': { id: 'dalle-nom-long', module: 'dalle',
          nom: 'Nom long', chantier: 'Réalex', dossier: '', indice: 'A', cree: t0, modifie: t0, etat: { version: 3, dalles: [{ nom: n }], actif: 0 }, resume: null, vignette: '' } })); }, LONG);
        await pretN(tl, { apres: await ouvrir(tl, `${BASE}/dalle?note=dalle-nom-long`) });
        await calmeN(tl);
        const nl = await tl.evaluate((echec) => { const al = document.getElementById('et-alerte');
          return { echec, vu: al.checkVisibility({ visibilityProperty: true, opacityProperty: true }),
            texte: al.querySelector('.et-alerte-txt').textContent, nom: (document.querySelector('.panel.left .phead input.et-elt-nom') || {}).value || '',
            garde: JSON.parse(localStorage.getItem('stab.notes.v1'))['dalle-nom-long'].etat.dalles[0].nom.length }; }, !!(await echecEcran(tl)));
        verif('nappes · téléphone : une note dont la dalle a un nom de 81 caractères S\'OUVRE (avant : refusée tout entière) — le nom coupé à 60, et le message le dit dès l\'ouverture',
          !nl.echec && nl.vu && /coupé à 60/.test(nl.texte) && /\(81 caractères\)/.test(nl.texte) && nl.nom === LONG.slice(0, 60).trimEnd() && nl.garde <= 60, JSON.stringify(nl));
        await tl.screenshot({ path: path.join(OUT, 'site_dalle_nom_long_tel.png') });
        verif('nappes · téléphone : la note au nom long, aucune erreur JavaScript', !tl.erreurs.length, tl.erreurs.join(' | ').slice(0, 300));
        await ctl.close();
      }
      await t.tap('.mtabs [data-onglet="resultat"]');
      await t.waitForTimeout(250);
      const aT = await lireAvis(t);
      await t.screenshot({ path: path.join(OUT, 'site_nappes_avis_tel.png') });
      verif('nappes · téléphone : l\'avis d\'une note d\'avant se lit en tête de l\'onglet Résultat (le même composant qu\'au PC)',
        aT.vu && AVIS.test(aT.texte) && !aT.grave, JSON.stringify(aT));
      verif('nappes · téléphone : aucune erreur JavaScript', !t.erreurs.length, t.erreurs.join(' | ').slice(0, 300));
      await ct.close();
      // DAL5b (13/11/2026 ; avant : S5, la nappe X posée sur le renfort Y) : un RENFORT PRINCIPAL 3 Ø20 en inf. Y sur un TREILLIS
      // unique — posé SUR le treillis, sur sa couche X la plus haute (le renfort S3 3 Ø12, posé à 46, dessus 52) : à 52 + 10 = 62 mm
      // (lot 3, la règle de position : les positions RÉELLES, au contact ; c'était 70, à l'arrondi ⌈Ø/2⌉ — le harnais suit). Ses points
      // passent AU-DESSUS des traits X sans les traverser — le bas des points AU CONTACT du haut du trait du renfort X, 2 mm au-dessus
      // de celui des fils X ; les fils X restent soudés sur les fils Y (45) ; la
      // légende commune le dit (« R1 Y · 3 Ø20 · axe à 62 · sur renfort X ») et TIENT dans sa colonne. Ce que l'œil voit : le bas des
      // points et le haut des traits, lus à l'écran (matrice de l'écran du dessin), visibles ; le bout de la plus longue ligne de la
      // nappe inférieure et le début de la colonne de la supérieure, à l'écran.
      const mesureS5 = () => {
        const v = document.querySelector('#stage .view.on');
        const vis = (e) => !!e && e.checkVisibility({ visibilityProperty: true, opacityProperty: true });
        const pts = v ? [...v.querySelectorAll('[data-sel="s0.inf_y-1"] circle')].filter(vis) : [];
        const trait = v && v.querySelector('[data-sel="s0.inf_x-0"] line');
        const renfX = v && v.querySelector('[data-sel="s0.inf_x-1"] line');
        if (!pts.length || !vis(trait) || !vis(renfX)) return { vu: false, pts: pts.length };
        const haut = (l) => { const m = l.getScreenCTM(); return m.d * (l.y1.baseVal.value - parseFloat(l.getAttribute('stroke-width')) / 2) + m.f; };
        const m = trait.getScreenCTM();
        const bas = Math.max(...pts.map((c) => { const mc = c.getScreenCTM(); return mc.d * (c.cy.baseVal.value + c.r.baseVal.value) + mc.f; }));
        // (DAL5 : la légende COMMUNE des deux coupes — chaque armature une fois, le treillis en une entrée et ses deux axes ensemble)
        const leg = [...v.querySelectorAll('text')].filter((t) => (/^R\d [XY] · .* · axe à \d+ · sur .+$/.test(t.textContent) || /^axes : Y à \d+ · X à \d+$/.test(t.textContent)) && vis(t)).map((t) => t.textContent);
        const champ = document.querySelector('#donnees input[data-chemin="sections/0/faces/inf_y/couches/1/dist"]');
        // les deux colonnes de chaque légende : le début des supérieures, le bout de la plus longue ligne des inférieures (px)
        const textes = [...v.querySelectorAll('text')].filter(vis);
        // (DAL9, 13/11/2026 : « Armature supérieure », plus « Nappe supérieure » — le harnais suit le libellé)
        const supG = Math.min(...textes.filter((t) => t.textContent === 'Armature supérieure').map((t) => t.getBoundingClientRect().left));
        const infD = Math.max(...textes.filter((t) => /^(Treillis |R\d |[XY] · |axes : )/.test(t.textContent) && t.getBoundingClientRect().left < supG - 1).map((t) => t.getBoundingClientRect().right));
        return { vu: true, pts: pts.length, ecartFils: (haut(trait) - bas) / m.d, ecartRenfX: (haut(renfX) - bas) / m.d, px_mm: m.d, leg, place: champ && champ.placeholder,
          jeu_legende_px: supG - infD };
      };
      const legT = (x) => x.leg.length === 4 && x.leg.filter((l) => l === 'axes : Y à 35 · X à 45').length === 2
        && x.leg.includes('R1 Y · 3 Ø20 · axe à 62 · sur renfort X') && x.leg.includes('R1 X · 3 Ø12 · axe à 46 · sur la base Y');
      if (!(await g.$eval('#donnees .sec[data-sec="arm"]', (x) => x.classList.contains('open')))) await g.click('#donnees .sec[data-sec="arm"] > .sechd');
      await g.waitForTimeout(150);
      await g.$eval('#donnees .et-add[data-chemin="sections/0/faces/inf_y/couches/+"]', (x) => x.click());
      await calmeN(g);
      await g.selectOption('#donnees select[data-chemin="sections/0/faces/inf_y/couches/1/d"]', '20');
      await calmeN(g);
      await g.click('#vues [data-vue="c0"]');
      await g.waitForTimeout(250);
      const s5 = await g.evaluate(mesureS5);
      await g.screenshot({ path: path.join(OUT, 'site_nappes_s5_pc.png') });
      verif('nappes · PC : DAL5b — un renfort principal 3 Ø20 en inf. Y sur le treillis : ses points AU-DESSUS des traits X, sans les traverser (leur bas au contact du haut du trait du renfort X, la position réelle, et 2 mm au-dessus de celui des fils X, restés à 45 mm, soudés) ; la légende commune dit « R1 Y · 3 Ø20 · axe à 70 · sur renfort X », « R1 X · 3 Ø12 · axe à 50 · sur la base Y » et les axes des deux treillis, une fois chacun, et chaque ligne de la nappe inférieure s\'arrête avant la colonne de la supérieure ; le champ du renfort Y dit « auto · 7 »',
        s5.vu && s5.ecartRenfX > -0.3 && s5.ecartRenfX < 0.3 && s5.ecartFils > 1.7 && s5.ecartFils < 2.3 && legT(s5) && s5.place === 'auto · 6,2'
        && s5.jeu_legende_px > 0, JSON.stringify(s5));
      // au téléphone (R1 : le même dessin, la même note) — l'onglet Dessin
      const ct5 = await b.newContext({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 2, isMobile: true, hasTouch: true, storageState: await c.storageState() });
      const t5 = await ct5.newPage();
      t5.erreurs = [];
      t5.on('pageerror', (e) => t5.erreurs.push(e.message));
      await pretN(t5, { apres: await ouvrir(t5, g.url()) });
      await calmeN(t5);
      await t5.tap('.mtabs [data-onglet="dessin"]');
      await t5.waitForTimeout(250);
      await t5.tap('#vues [data-vue="c0"]').catch(() => {});
      await t5.waitForTimeout(300);
      const s5T = await t5.evaluate(mesureS5);
      await t5.screenshot({ path: path.join(OUT, 'site_nappes_s5_tel.png') });
      verif('nappes · téléphone : DAL5b — la même coupe, le renfort Y Ø20 au-dessus des traits X (au contact du renfort X, 2 mm au-dessus des fils X), la légende commune, qui tient dans ses colonnes',
        s5T.vu && s5T.ecartRenfX > -0.3 && s5T.ecartRenfX < 0.3 && s5T.ecartFils > 1.7 && s5T.ecartFils < 2.3 && legT(s5T)
        && s5T.jeu_legende_px > 0, JSON.stringify(s5T));
      verif('nappes · téléphone (DAL5b) : aucune erreur JavaScript', !t5.erreurs.length, t5.erreurs.join(' | ').slice(0, 300));
      await ct5.close();
      verif('nappes : aucune erreur JavaScript', !g.erreurs.length, g.erreurs.join(' | ').slice(0, 300));
    } catch (x) {
      verif('nappes : le parcours va au bout', false, String(x.message).split('\n').slice(0, 3).join(' | '));
      await g.screenshot({ path: path.join(OUT, 'site_nappes_echec.png') }).catch(() => {});
    }
    await c.close();
  }

  // ---------------------------------------------------------------- un fichier .stab piégé
  // Un .stab vient d'ailleurs (un collègue, un courriel) : rien de ce qu'il porte ne doit s'exécuter dans la page. Deux
  // fichiers : l'un que le moteur refuse (son dessin piégé n'est alors jamais remplacé par celui du moteur), l'autre
  // valide mais aux noms piégés (note, chantier, poutre, section).
  if (!FILTRE || FILTRE === 'piege') {
    const piege = (n) => `<img src="x" onerror="window.__piege=${n}">`;
    const stab = (note) => ({ name: 'piege.stab', mimeType: 'application/json', buffer: Buffer.from(JSON.stringify({ format: 'stab', version: 1, note })) });
    const nAvant = erreurs.length;
    await p.goto(`${BASE}/index.html`);
    await Promise.all([p.waitForNavigation(), p.setInputFiles('#importer', stab({ module: 'poutre', nom: 'Note refusée', chantier: piege(1),
      dossier: piege(2), indice: piege(3), etat: { poutres: 'abîmé' }, vignette: piege(4), resume: { taux: piege(5), niveau: `"><b>${piege(6)}` } }))]);
    await pret();
    {
      const be = await bandeauErreur(p);
      verif('.stab abîmé : le moteur le refuse et la page le dit — le bandeau rouge VU, « n\'a pas pu démarrer », « Recharger » VU sous le doigt (PC)',
        be.ecran === 'erreur' && bandeauDit(be), JSON.stringify(be).slice(0, 400));
      // le même fichier au téléphone : son bandeau est dans les onglets (le sien, VU)
      const ctT = await b.newContext({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 2, isMobile: true, hasTouch: true });
      const pT = await ctT.newPage();
      try {
        await pT.goto(`${BASE}/index.html`);
        await Promise.all([pT.waitForNavigation(), pT.setInputFiles('#importer', stab({ module: 'poutre', nom: 'Note refusée', chantier: 'Essai', etat: { poutres: 'abîmé' } }))]);
        await pretEcran(pT);
        const bt = await bandeauErreur(pT);
        verif('.stab abîmé : le moteur le refuse et la page le dit — au téléphone aussi (le bandeau rouge VU, « Recharger » VU sous le doigt)',
          bt.ecran === 'erreur' && bandeauDit(bt), JSON.stringify(bt).slice(0, 400));
        await pT.screenshot({ path: path.join(OUT, 'site_stab_abime_tel.png') }).catch(() => {});
      } catch (x) { verif('.stab abîmé (téléphone) : le parcours va au bout', false, String(x.message).split('\n')[0]); } finally { await ctT.close(); }
    }
    // deux sections : la vue « Toutes les sections » écrit leurs noms dans le dessin
    const e2 = { poutres: [{ nom: piege(7), b: 25, h: 50, sections: [{ nom: piege(8), M_inf: 80, V: 40 }, { nom: piege(11), M_sup: 50, V: 30 }] }], actif: 0 };
    await p.goto(`${BASE}/index.html`);
    await Promise.all([p.waitForNavigation(), p.setInputFiles('#importer', stab({ module: 'poutre', nom: piege(9), chantier: piege(10), etat: e2 }))]);
    await pret();
    await calme();
    const etabli = await p.evaluate(() => ({ piege: window.__piege, img: document.querySelectorAll('img[src="x"]').length, nom: document.getElementById('nom-note').value }));
    verif('.stab aux noms piégés : la note s\'ouvre, les noms s\'affichent comme du texte, rien ne s\'exécute',
      etabli.piege === undefined && etabli.img === 0 && etabli.nom.startsWith('<img'), JSON.stringify(etabli));
    await p.goto(`${BASE}/index.html`);
    await p.waitForTimeout(300);
    const accueil = await p.evaluate(() => ({ piege: window.__piege, img: document.querySelectorAll('img[src="x"]').length }));
    verif('accueil après deux .stab piégés : aucun code du fichier ne s\'exécute (dessin, résumé, chantier, indice)',
      accueil.piege === undefined && accueil.img === 0, JSON.stringify(accueil));
    // les erreurs attendues (le moteur qui refuse le fichier abîmé) ne comptent pas ; une exception non rattrapée, si
    const recues = erreurs.splice(nAvant);
    const autres = recues.filter((x) => !/Traceback|ValueError|refus/.test(x));
    verif('.stab abîmé : seules les erreurs du refus, aucune exception de la page', !autres.length, `${recues.length} message(s) du refus${autres.length ? ' · ' + autres.join(' | ').slice(0, 300) : ''}`);
    // les deux notes piégées ont servi : elles quittent l'accueil (la capture finale montre les vraies notes)
    await p.evaluate(() => {
      const k = 'stab.notes.v1', notes = JSON.parse(localStorage.getItem(k) || '{}');
      for (const [id, x] of Object.entries(notes)) if (/__piege|Note refusée/.test(`${x.nom} ${x.chantier}`)) delete notes[id];
      localStorage.setItem(k, JSON.stringify(notes));
    });
  }

  //   filtre « bibliotheque » : la page Bibliothèque Béton armé (docs/site/BIBLIOTHEQUES.md § 2.2), aux quatre formats.
  //   Chaque rubrique : le tableau se voit D'UN COUP (PC et tablette : son cadre ne défile ni en hauteur ni en largeur),
  //   la case allumée est à l'écran, rien ne déborde ; puis les gestes (PC) : une case cliquée règle les paramètres, un
  //   paramètre réglé allume la case, « Pourquoi ? » s'ouvre et se ferme, l'adresse garde l'état et le restitue.
  //   D'abord la CARTE de la bibliothèque à l'accueil (docs/site/BIBLIOTHEQUES.md § 2.1, révision du 09/11/2026 :
  //   « elle serait beaucoup moins large et plus haute, et les modules seraient à droite ») : au PC et à la tablette, la
  //   carte occupe UNE colonne (pas plus large qu'une tuile), sur TOUTE la hauteur du bloc de ses modules, à GAUCHE de
  //   chacun d'eux, aucun sous elle ; les modules sur les lignes de colonnes des familles sans bibliothèque (un seul
  //   rythme) ; « Bibliothèque », le titre et les six rubriques visibles, dans la carte, aucun coupé. Au téléphone : la
  //   carte pleine largeur, en tête de la liste de sa famille. Thème sombre : la carte reste distincte d'une tuile.
  const FORMATS_BIB = [['pc', 1440, 900, false], ['tablette', 1180, 820, false], ['portrait', 820, 1180, false], ['tel', 390, 844, true]];
  // (01/12/2026) le filtre « bibliotheque_acier » joue la Bibliothèque Acier seule (les profilés, les nuances, les
  // boulons, les barres) — quelques minutes plutôt que le filtre entier ; « bibliotheque » la joue avec le reste
  if (!FILTRE || FILTRE === 'bibliotheque' || FILTRE === 'bibliotheque_acier') {
    const ACIER_SEUL = FILTRE === 'bibliotheque_acier';
    const mesureAccueilBib = (pg) => pg.evaluate(() => {
      const vu = (e) => !!e && e.checkVisibility({ visibilityProperty: true, opacityProperty: true });
      const R = (e) => e.getBoundingClientRect();
      const plage = (e) => { const g = document.createRange(); g.selectNodeContents(e); return g.getBoundingClientRect(); };
      const familles = [...document.querySelectorAll('.accueil .famille')].map((f) => {
        const tuiles = [...f.querySelectorAll('.tile:not(.biblio)')].filter(vu);
        const rt = tuiles.map(R);
        const o = { fam: f.dataset.fam, n: tuiles.length, gauches: [...new Set(rt.map((t) => Math.round(t.left)))].sort((a, b) => a - b),
          large: Math.round(Math.max(...rt.map((t) => t.width))), haut: Math.round(Math.min(...rt.map((t) => t.top))), hautT: Math.round(Math.max(...rt.map((t) => t.height))) };
        // les PISTES de la grille du bloc (la grille de la charte : ses colonnes, vides comprises) — leurs bords gauches, lus sur
        // la grille elle-même (une famille peut ne pas remplir toutes ses colonnes : « Autres » n'a que trois modules)
        const grille = f.querySelector(':scope > .tiles');
        if (grille) {
          const gs = getComputedStyle(grille), gr = R(grille), ecart = parseFloat(gs.columnGap) || 0;
          let x = gr.left + (parseFloat(gs.borderLeftWidth) || 0) + (parseFloat(gs.paddingLeft) || 0);
          o.pistes = gs.gridTemplateColumns.split(' ').map(parseFloat).filter((l) => l > 0).map((l) => { const g0 = Math.round(x); x += l + ecart; return g0; });
        } else o.pistes = [];
        const carte = f.querySelector('.tile.biblio');
        if (carte) {
          // (sans le bloc .fam-b — l'ancienne forme, la carte DANS la grille des modules — on mesure la grille qui la porte :
          //  les contrôles rougissent sur ce que l'œil voit, sans que la mesure ne tombe)
          const c = R(carte), bloc = R(f.querySelector('.fam-b > .tiles') || carte.parentElement), cadre = R(f.querySelector('.fam-b') || carte.parentElement);
          const textes = [...carte.querySelectorAll('.nm, .bib-r li')];
          o.carte = { vu: vu(carte), g: Math.round(c.left), d: Math.round(c.right), h: Math.round(c.top), b: Math.round(c.bottom), l: Math.round(c.width), t: Math.round(c.height) };
          o.bloc = { h: Math.round(bloc.top), b: Math.round(bloc.bottom), l: Math.round(cadre.width) };
          o.aDroite = rt.every((t) => t.left >= c.right - 0.5);
          o.sous = rt.filter((t) => t.left < c.right - 0.5).length;
          o.audessus = rt.filter((t) => t.top < c.bottom - 0.5).length;
          o.hors = textes.filter((e) => { const r = R(e), k = plage(e); return !vu(e) || r.width < 1 || [r, k].some((q) => q.left < c.left - 0.5 || q.right > c.right + 0.5 || q.top < c.top - 0.5 || q.bottom > c.bottom + 0.5); })
            .map((e) => e.textContent.trim().slice(0, 30));
          o.coupes = textes.filter((e) => e.scrollWidth > e.clientWidth + 1 || plage(e).width > R(e).width + 0.5).map((e) => e.textContent.trim().slice(0, 30));
          o.rubriques = [...carte.querySelectorAll('.bib-r li')].filter(vu).map((e) => e.textContent.trim()).join(',');
          o.titre = carte.querySelector('.nm').textContent.replace(/\s+/g, ' ').trim();
          // (petits chantiers, 10/11/2026) les rangées de ses modules, lues à l'écran ; l'icône au-dessus du titre ou à sa gauche
          o.rangees = new Set(rt.map((t) => Math.round(t.top))).size;
          const ri = R(carte.querySelector('.modic')), rn = R(carte.querySelector('.nm'));
          o.icone = ri.bottom <= rn.top + 0.5 ? 'dessus' : ri.right <= rn.left + 0.5 ? 'gauche' : 'autre';
          const t0 = tuiles[0] ? getComputedStyle(tuiles[0]) : null, cs = getComputedStyle(carte);
          o.distincte = !!t0 && cs.borderTopColor !== t0.borderTopColor && getComputedStyle(carte.querySelector('.modic')).backgroundColor !== getComputedStyle(tuiles[0].querySelector('.modic')).backgroundColor;
        }
        return o;
      });
      return { familles, deborde: document.documentElement.scrollWidth > innerWidth, theme: document.documentElement.dataset.theme || 'clair' };
    });
    // PC et tablette : chaque carte au plus large comme une tuile, sur toute la hauteur du bloc de ses modules, à gauche de chacun
    const etroiteHaute = (avec) => avec.every((f) => f.n >= 1 && f.carte.l <= f.large + 1 && f.carte.l >= 0.8 * f.large && Math.abs(f.carte.h - f.bloc.h) <= 1
      && Math.abs(f.carte.b - f.bloc.b) <= 1 && f.carte.t >= 2 * 52 && f.aDroite && f.sous === 0);
    // un seul rythme : les MÊMES pistes pour le bloc de chaque famille (la grille de la charte) ; les tuiles des familles sans
    // bibliothèque sur ces pistes ; la carte sur la première, ses modules sur les SUIVANTES, et ils les REMPLISSENT (autant de
    // colonnes occupées que le permettent leur nombre et la grille — une pile d'une seule colonne à côté de la carte, des
    // colonnes vides au bout, serait un défaut)
    const rythme = (familles) => {
      const lignes = familles.length ? familles[0].pistes : [], sur = (x, ls) => ls.some((l) => Math.abs(l - x) <= 1);
      return lignes.length >= 2 && familles.every((f) => f.pistes.length === lignes.length && f.pistes.every((x, i) => Math.abs(x - lignes[i]) <= 1))
        && familles.filter((f) => !f.carte).every((f) => f.gauches.every((x) => sur(x, lignes)))
        && familles.filter((f) => f.carte).every((f) => Math.abs(f.carte.g - lignes[0]) <= 1 && f.gauches.every((x) => sur(x, lignes.slice(1)))
          && f.gauches.length === Math.min(f.n, lignes.length - 1));
    };
    if (!ACIER_SEUL) for (const [nomF, opts, sombre] of [['PC 1440', { viewport: { width: 1440, height: 900 } }], ['PC 1280', { viewport: { width: 1280, height: 800 } }],
      ['tablette 1180', { viewport: { width: 1180, height: 820 }, hasTouch: true }], ['tablette 1024', { viewport: { width: 1024, height: 768 }, hasTouch: true }],
      ['portrait 820', { viewport: { width: 820, height: 1180 }, hasTouch: true }], ['petite tablette 701', { viewport: { width: 701, height: 1000 }, hasTouch: true }],
      ['téléphone', { ...devices['iPhone 13'] }],
      ['PC 1440 sombre', { viewport: { width: 1440, height: 900 } }, true], ['téléphone sombre', { ...devices['iPhone 13'] }, true]]) {
      if (ACIER_SEUL) break;                       // (filtre « bibliotheque_acier » : la Bibliothèque Acier seule)
      const c = await b.newContext({ deviceScaleFactor: 2, ...opts });
      if (sombre) await c.addInitScript(() => { try { localStorage.setItem('stab.theme', 'dark'); } catch (e) { /* le thème du système */ } });
      const g = await c.newPage();
      g.erreurs = [];
      g.on('pageerror', (e) => g.erreurs.push(e.message));
      await g.goto(`${BASE}/index.html`);
      await g.waitForTimeout(300);
      const m = await mesureAccueilBib(g);
      const tel = nomF.startsWith('téléphone');
      const avec = m.familles.filter((f) => f.carte);
      // (01/12/2026, le harnais SUIT : la quatrième rubrique de l'Acier, « Barres »)
      verif(`accueil · ${nomF} : chaque bibliothèque a sa carte, « Bibliothèque Béton armé » (six rubriques) et « Bibliothèque Acier » (quatre), toutes visibles dans leur carte, aucune coupée, rien ne déborde${sombre ? ' (thème sombre)' : ''}`,
        avec.length >= 2 && avec.some((f) => f.fam === 'beton' && f.titre === 'Bibliothèque Béton armé' && f.rubriques === 'Bétons,Aciers,Sections,Enrobages,Ancrages,Hourdis')
        && avec.some((f) => f.fam === 'acier' && f.titre === 'Bibliothèque Acier' && f.rubriques === 'Profilés,Nuances,Boulons,Barres')
        && avec.every((f) => f.carte.vu && !f.hors.length && !f.coupes.length) && !m.deborde && (!sombre || m.theme === 'dark'), JSON.stringify({ avec, deborde: m.deborde, theme: m.theme }));
      if (!tel) {
        verif(`accueil · ${nomF} : la carte est ÉTROITE et HAUTE — une colonne (≤ une tuile), toute la hauteur du bloc de ses modules, à GAUCHE de chacun, aucun sous elle`,
          etroiteHaute(avec), JSON.stringify(avec.map((f) => ({ fam: f.fam, carte: f.carte, bloc: f.bloc, large: f.large, n: f.n, sous: f.sous }))));
        // (petits chantiers, 10/11/2026) de 701 à 1 360 px comme au PC : les cinq modules du Béton et de l'Acier sur DEUX rangées
        // (ils en prenaient trois, la carte aussi) ; la carte, plus étroite, pose son icône AU-DESSUS du titre ; au PC large, à gauche
        const etroit = (opts.viewport || {}).width <= 1360;
        // (11/11/2026 : « Autres » a sa bibliothèque — le harnais SUIT : la règle des deux rangées vaut pour le Béton et l'Acier ;
        //  « Autres » n'a qu'une rangée de modules, et sa carte garde la hauteur de DEUX rangées — demande de l'ingénieur : « le
        //  rectangle Bibliothèque de même dimension qu'au-dessus », en attendant que la famille se complète — elle s'est
        //  complétée le 14/11/2026 : le Générateur SAF est son quatrième module, sa famille a désormais DEUX rangées)
        const grandes = avec.filter((f) => f.fam !== 'autres');
        verif(`accueil · ${nomF} : les modules du Béton et de l'Acier sur DEUX rangées, la carte à leur hauteur (120 px), son icône ${etroit ? 'AU-DESSUS du' : 'à gauche du'} titre`,
          grandes.length === 2 && grandes.every((f) => f.rangees === 2 && Math.abs(f.carte.t - 120) <= 1 && f.icone === (etroit ? 'dessus' : 'gauche')),
          JSON.stringify(avec.map((f) => ({ fam: f.fam, rangees: f.rangees, carte: f.carte.t, icone: f.icone }))));
        const fo = avec.find((f) => f.fam === 'autres');
        verif(`accueil · ${nomF} : la carte « Bibliothèque Autres » (Poutres, Plaques, Sections) a la hauteur de DEUX rangées (120 px, comme celles du dessus) — sa famille en a deux depuis le Générateur SAF —, ses modules à la hauteur d'une tuile`,
          !!fo && fo.titre === 'Bibliothèque Autres' && fo.rubriques === 'Poutres,Plaques,Sections' && fo.rangees === 2 && Math.abs(fo.carte.t - 120) <= 1
          && fo.hautT <= Math.max(...grandes.map((f) => f.hautT)) + 1 && fo.icone === (etroit ? 'dessus' : 'gauche'),
          JSON.stringify(fo && { rangees: fo.rangees, carte: fo.carte, hautT: fo.hautT, rubriques: fo.rubriques, icone: fo.icone }));
        verif(`accueil · ${nomF} : un seul rythme de colonnes — la carte sur la première, ses modules sur TOUTES les suivantes, celles des familles sans bibliothèque`,
          rythme(m.familles), JSON.stringify({ pistes: m.familles.map((f) => [f.fam, f.pistes]), avec: avec.map((f) => [f.carte.g, f.gauches]) }));
        if (nomF === 'PC 1440') {
          // BIB5 (« l'Acier aura sa bibliothèque sans rien recoder ») : la carte d'une bibliothèque Acier posée dans la page sous
          // la forme que construire rend (tests/test_site_web.py, bibliothèque d'essai : .tiles.fam-b = la carte, puis la grille
          // des modules) — la forme tient et les deux contrôles ci-dessus restent verts. (Relecture du 09/11/2026 : déduites des
          // tuiles d'une famille SANS bibliothèque, les lignes de colonnes n'étaient plus que trois à 1 440 dès que « Autres »
          // restait seule — trois modules sur quatre colonnes — et ces contrôles rougissaient sur une forme juste.) Et une
          // famille de PEU de modules (« Autres », trois : une seule rangée, plus basse que la carte) garde des tuiles à la
          // hauteur d'une tuile (elles s'étiraient à 120 px).
          // (BIB5 fait : la carte Acier est la VRAIE ; seule « Autres » reçoit une carte d'essai — une famille qui a déjà sa
          //  carte est laissée telle quelle : le harnais SUIT)
          const tuileH = Math.max(...m.familles.map((f) => f.hautT));
          await g.evaluate(() => {
            for (const [k, nom] of [['acier', 'Acier'], ['autres', 'Autres']]) {
              const fam = document.querySelector(`.famille[data-fam="${k}"]`), grille = fam && fam.querySelector(':scope > .tiles');
              if (!grille || fam.querySelector('.tile.biblio')) continue;
              const carte = document.querySelector('.tile.biblio').cloneNode(true);
              carte.dataset.bibliotheque = `essai-${k}`; carte.setAttribute('href', `bibliotheque-essai-${k}`); carte.querySelector('.bib-t').textContent = nom;
              const bloc = document.createElement('div'); bloc.className = 'tiles fam-b'; bloc.append(carte); grille.replaceWith(bloc); bloc.append(grille);
            }
          });
          await g.waitForTimeout(150);
          const ms = await mesureAccueilBib(g), avecS = ms.familles.filter((f) => f.carte);
          // (11/11/2026 : « Autres » a désormais SA carte ; la boucle ci-dessus ne pose plus rien — le contrôle mesure les trois vraies)
          verif(`accueil · ${nomF} : les trois bibliothèques (Béton armé, Acier, Autres — trois modules) prennent la même forme — étroites et hautes, leurs modules à droite à la hauteur d'une tuile, un seul rythme de colonnes`,
            avecS.length === 3 && ['acier', 'autres'].every((k) => avecS.some((f) => f.fam === k)) && etroiteHaute(avecS) && rythme(ms.familles)
            && ms.familles.every((f) => f.hautT <= tuileH + 1),
            JSON.stringify({ tuileH, pistes: ms.familles.map((f) => [f.fam, f.pistes]), avec: avecS.map((f) => [f.fam, f.carte.g, f.carte.l, f.carte.t, f.gauches, f.hautT]) }));
          await g.reload();
          await g.waitForTimeout(300);
        }
      } else {
        verif(`accueil · ${nomF} : la carte pleine largeur, en tête de la liste de sa famille, les modules dessous`,
          avec.every((f) => f.carte.l >= f.bloc.l - 2 && f.audessus === 0 && f.carte.b <= f.haut + 1), JSON.stringify(avec.map((f) => ({ carte: f.carte, bloc: f.bloc, haut: f.haut }))));
      }
      verif(`accueil · ${nomF} : la carte se distingue d'une tuile de calcul (contour et icône de l'accent)`, avec.every((f) => f.distincte), JSON.stringify(avec.map((f) => f.distincte)));
      verif(`accueil · ${nomF} : aucune erreur JavaScript`, !g.erreurs.length, g.erreurs.join(' | ').slice(0, 300));
      await g.screenshot({ path: path.join(OUT, `site_accueil_biblio_${nomF.replace(/ /g, '_').replace('é', 'e').replace('é', 'e')}.png`), fullPage: tel });
      await c.close();
    }

    const RUBRIQUES_BIB = ['betons', 'aciers', 'sections', 'enrobages', 'ancrages', 'hourdis'];
    const attendreBib = async (pg) => {
      await pretEcran(pg);
      await pg.waitForFunction(() => {
        const c = document.getElementById('bib-corps');
        return c && c.getAttribute('aria-busy') !== 'true' && document.querySelector('#bib-tableau .bib-tab, #bib-tableau .bib-vide');
      }, null, { timeout: 180000 });
    };
    const calmeBib = async (pg) => { await pg.waitForTimeout(60); await attendreBib(pg); };
    // ce que l'œil voit : le tableau entier dans son cadre, le cadre dans l'écran, la case allumée visible, la bande visible
    const mesureBib = (pg) => pg.evaluate(() => {
      const vis = (e) => !!e && e.checkVisibility({ visibilityProperty: true, opacityProperty: true });
      const cadre = document.getElementById('bib-tableau');
      const r = cadre.getBoundingClientRect();
      const cur = document.querySelector('#bib-tableau .cur');
      const rc = cur ? cur.getBoundingClientRect() : null;
      const bande = document.getElementById('bib-bande').getBoundingClientRect();
      const large = (e) => { const g = document.createRange(); g.selectNodeContents(e); return g.getBoundingClientRect().width; };
      const coupes = [...document.querySelectorAll('.bib-m .bib-mt, .bib-pl, .bib-tab th.nm, .bib-bande-b .btn span')]
        .filter(vis).filter((e) => e.scrollWidth > e.clientWidth + 1 || large(e) > e.getBoundingClientRect().width + 0.01).map((e) => e.textContent.trim().slice(0, 40));
      // le bouton RETENU d'un segment de la barre tient dans son groupe (à la tablette, les 44 px des cibles de l'établi le
      // faisaient dépasser de 14 px d'un groupe de 30 px : il recouvrait le libellé au-dessus — 10/11/2026)
      const segs = [...document.querySelectorAll('#bib-barre .seg')].filter(vis).map((s) => { const q = s.querySelector('button.on');
        if (!q) return null; const a = s.getBoundingClientRect(), z = q.getBoundingClientRect();
        return [q.textContent.trim().slice(0, 24), Math.round(Math.max(0, a.top - z.top) + Math.max(0, z.bottom - a.bottom))]; }).filter((x) => x && x[1] > 0);
      return { segs, deborde: document.documentElement.scrollWidth > innerWidth, defileY: cadre.scrollHeight > cadre.clientHeight + 1, defileX: cadre.scrollWidth > cadre.clientWidth + 1,
        cadre: [Math.round(r.width), Math.round(r.height)], cadreDansEcran: r.bottom <= innerHeight + 1 && r.right <= innerWidth + 1,
        curVisible: !!rc && rc.top >= r.top - 1 && rc.bottom <= r.bottom + 1 && rc.left >= r.left - 1 && rc.right <= r.right + 1 && vis(cur),
        bandeVisible: bande.height > 30 && bande.bottom <= innerHeight + 1, coupes, titre: document.getElementById('bib-titre').textContent,
        // (02/12/2026) « Résistance des barres » n'a plus de bande : la valeur retenue est le premier résultat de sa FICHE,
        // et la bande vide ne se voit pas
        sansBande: !vis(document.getElementById('bib-bande')),
        valeur: (document.querySelector('.bib-val') || document.querySelector('#bib-tableau .brs-f .brs-val dd > b') || {}).textContent,
        vide: !!document.querySelector('#bib-tableau .bib-vide') };
    });
    if (!ACIER_SEUL) for (const [nomF, w, h, tel] of FORMATS_BIB) {
      const c = await b.newContext({ viewport: { width: w, height: h }, deviceScaleFactor: 2, isMobile: tel, hasTouch: tel });
      const g = await c.newPage();
      g.erreurs = [];
      g.on('pageerror', (e) => g.erreurs.push(e.message));
      g.on('console', (m) => { if (m.type() === 'error') g.erreurs.push(m.text().slice(0, 300)); });
      await g.goto(`${BASE}/bibliotheque-beton`);
      await attendreBib(g);
      for (const r of RUBRIQUES_BIB) {
        await g.click(`.bib-m[data-rubrique="${r}"]`);
        await calmeBib(g);
        const m = await mesureBib(g);
        const url = new URL(g.url());
        verif(`bibliothèque ${nomF} · ${r} : la rubrique s'ouvre, son titre et son adresse (?rubrique=${r})`, m.titre.length > 3 && url.searchParams.get('rubrique') === r, `${m.titre} · ${url.search}`);
        verif(`bibliothèque ${nomF} · ${r} : rien ne déborde, aucun nom coupé`, !m.deborde && !m.coupes.length, m.coupes.join(', '));
        verif(`bibliothèque ${nomF} · ${r} : le bouton retenu de chaque segment de la barre tient dans son groupe`, !m.segs.length, JSON.stringify(m.segs));
        if (!tel) {
          verif(`bibliothèque ${nomF} · ${r} : le tableau se voit d'un coup (son cadre ne défile pas) et tient dans l'écran avec la bande`,
            !m.defileY && !m.defileX && m.cadreDansEcran && m.bandeVisible, JSON.stringify(m));
        } else {
          verif(`bibliothèque ${nomF} · ${r} : le cadre du tableau et la bande sont dans la page`, m.cadre[0] > 200 && m.cadre[1] > 120, JSON.stringify(m.cadre));
        }
        verif(`bibliothèque ${nomF} · ${r} : la case allumée est visible, la valeur retenue est écrite`, m.curVisible && /\d/.test(m.valeur || ''), JSON.stringify({ cur: m.curVisible, v: m.valeur }));
        await g.screenshot({ path: path.join(OUT, `site_bib_${r}_${nomF}.png`) });
      }
      if (nomF === 'pc') {
        // les gestes, sur les ancrages : la case cliquée règle Ø et classe ; Ø réglé allume la case ; « Pourquoi ? »
        await g.click('.bib-m[data-rubrique="ancrages"]');
        await calmeBib(g);
        const avant = await g.$eval('.bib-val', (x) => x.textContent);
        await g.click('#bib-tableau td[data-sel*="\\"phi\\": 25"][data-sel*="C40/50"]');
        await calmeBib(g);
        // (refonte du 01/12/2026, le harnais SUIT : Ø et classe ne sont plus des menus de la barre — la case les règle ; on
        //  les lit dans l'adresse et sur la case allumée)
        const apres = await g.evaluate(() => { const q = new URLSearchParams(location.search);
          return { v: document.querySelector('.bib-val').textContent, phi: q.get('phi'), classe: q.get('classe'), cur: document.querySelector('#bib-tableau .cur')?.dataset.sel,
            url: location.search, menus: document.querySelectorAll('#bib-barre [data-param="phi"], #bib-barre [data-param="classe"]').length }; });
        verif('bibliothèque pc · ancrages : cliquer la case [Ø 25 ; C40/50] règle Ø et classe (plus de menus Ø ni Béton dans la barre), la bande et l\'adresse suivent',
          apres.phi === '25' && apres.classe === 'C40/50' && apres.menus === 0 && apres.v !== avant && /phi=25/.test(apres.url) && /C40%2F50|C40\/50/.test(apres.url), JSON.stringify(apres));
        // au CLAVIER (le menu Ø n'est plus là) : la case allumée a le focus d'un Tab, quatre flèches vers le haut (25 → 20 → 16 →
        // 14 → 12), Entrée la choisit
        await g.focus('#bib-tableau td.cur');
        for (let k = 0; k < 4; k++) await g.keyboard.press('ArrowUp');
        await g.keyboard.press('Enter');
        await calmeBib(g);
        const cur = await g.$eval('#bib-tableau .cur', (x) => JSON.parse(x.dataset.sel));
        verif('bibliothèque pc · ancrages : au clavier, quatre flèches vers le haut et Entrée allument la case [Ø 12 ; C40/50]', cur.phi === 12 && cur.classe === 'C40/50', JSON.stringify(cur));
        await g.click('.bib-barre .seg[data-param="conditions"] button[data-valeur="mediocres"]');
        await calmeBib(g);
        const v2 = await g.$eval('.bib-val', (x) => x.textContent);
        verif('bibliothèque pc · ancrages : « autres conditions » change la valeur (η1 = 0,7)', v2 !== apres.v, `${apres.v} → ${v2}`);
        // (refonte du 01/12/2026, le harnais SUIT : la ligne de détail du téléphone porte aussi un bouton « Détail »
        //  [data-pourquoi], caché au PC — on vise celui de la bande)
        await g.click('#bib-bande [data-pourquoi]');
        await g.waitForTimeout(120);
        const pq = await g.evaluate(() => { const p = document.getElementById('bib-pourquoi'); return { ouvert: !p.hidden && p.checkVisibility(), lignes: p.querySelectorAll('.bib-pq-t tr').length, sources: p.querySelectorAll('.bib-src').length }; });
        verif('bibliothèque pc · ancrages : « Pourquoi ? » ouvre la justification (termes, sources)', pq.ouvert && pq.lignes >= 12 && pq.sources >= 1, JSON.stringify(pq));
        await g.screenshot({ path: path.join(OUT, 'site_bib_pourquoi_pc.png') });
        await g.keyboard.press('Escape');
        await g.waitForTimeout(80);
        verif('bibliothèque pc · ancrages : Échap ferme la justification', await g.$eval('#bib-pourquoi', (p) => p.hidden));
        // l'adresse restitue l'état
        const adresse = g.url();
        await g.goto(adresse);
        await attendreBib(g);
        const relu = await g.evaluate(() => ({ v: document.querySelector('.bib-val').textContent, cur: document.querySelector('#bib-tableau .cur')?.dataset.sel,
          cond: document.querySelector('.bib-barre .seg[data-param="conditions"] button.on')?.dataset.valeur }));
        verif('bibliothèque pc · ancrages : l\'adresse rouverte redonne le même état (Ø 12, C40/50, autres conditions, même valeur)',
          relu.v === v2 && JSON.parse(relu.cur).phi === 12 && relu.cond === 'mediocres', JSON.stringify(relu));
        // les enrobages : l'exemple de la NIT 260
        await g.goto(`${BASE}/bibliotheque-beton?rubrique=enrobages&onglet=tableaux&element=dalle&exposition=XC1&classe=C30%2F37&phi=12&phi_ext=0`);
        await attendreBib(g);
        const nit = await g.evaluate(() => ({ v: document.querySelector('.bib-val').textContent.replace(/\s/g, ''), cur: document.querySelector('#bib-tableau .cur')?.textContent,
          ligne: document.querySelector('#bib-tableau tr.on th.nm')?.textContent.trim().slice(0, 2) }));
        verif('bibliothèque pc · enrobages : l\'exemple de la NIT 260 (dalle XC1 C30/37 Ø 12) → 22 mm, case [S2 ; XC1] = 10', nit.v === '22mm' && nit.cur === '10' && nit.ligne === 'S2', JSON.stringify(nit));
        await g.click('.bib-barre .seg[data-param="vue"] button[data-valeur="feu"]');
        await calmeBib(g);
        verif('bibliothèque pc · enrobages : la vue « feu » montre le tableau 5.8 de la dalle', (await g.$$eval('#bib-tableau .bib-feu tbody tr', (x) => x.length)) === 6);
        await g.screenshot({ path: path.join(OUT, 'site_bib_enrobages_feu_pc.png') });
      }
      // les enrobages, deux onglets (Lot Q, 10/11/2026) : un POTEAU R 90 à μ_fi = 0,7 (350/53) et un VOILE REI 180, au PC
      // et au téléphone — « Calcul » (le dessin à l'échelle, la feuille, c_nom allumé) puis « Tableaux » (la case
      // allumée), l'adresse suit l'onglet ; ce que l'œil voit : le cadre tient au PC, aucun texte de dessin sous 6 px
      if (nomF === 'pc' || nomF === 'tel') {
        const vueEnr = () => g.evaluate(() => {
          const vis = (e) => !!e && e.checkVisibility({ visibilityProperty: true, opacityProperty: true });
          const cadre = document.getElementById('bib-tableau'), svg = cadre.querySelector('svg');
          let police = null;
          if (svg && vis(svg)) {
            const k = svg.getBoundingClientRect().width / svg.viewBox.baseVal.width;
            police = Math.min(...[...svg.querySelectorAll('text')].map((t) => parseFloat(getComputedStyle(t).fontSize) * k));
          }
          return { v: (document.querySelector('.bib-val') || {}).textContent?.replace(/\s/g, ''), cur: document.querySelector('#bib-tableau .cur')?.textContent.replace(/\s/g, ''),
            ligne: document.querySelector('#bib-tableau tr.on')?.dataset.terme || null, dessin: svg && vis(svg) ? Math.round(svg.getBoundingClientRect().width) : 0,
            police: police && Math.round(police * 10) / 10, defile: cadre.scrollHeight > cadre.clientHeight + 1, deborde: document.documentElement.scrollWidth > innerWidth,
            onglet: new URL(location.href).searchParams.get('onglet') };
        });
        await g.goto(`${BASE}/bibliotheque-beton?rubrique=enrobages&element=poteau&feu=R90&mu_fi=0.7&b=350`);
        await attendreBib(g);
        const pc1 = await vueEnr();
        verif(`bibliothèque ${nomF} · enrobages · poteau R 90, μ_fi = 0,7, b = 350 : « Calcul » ouvert par défaut, c_nom = 35 mm allumé dans la feuille, le dessin visible (textes ≥ 6 px)${tel ? '' : ', le cadre tient sans défiler'}`,
          pc1.v === '35mm' && pc1.ligne === 'cnom' && pc1.cur === '35mm' && pc1.dessin > 200 && pc1.police >= 6 && !pc1.deborde && (tel || !pc1.defile), JSON.stringify(pc1));
        await g.screenshot({ path: path.join(OUT, `site_bib_enrobages_poteau_calcul_${nomF}.png`), fullPage: tel });
        await g.click('.bib-barre .seg[data-param="onglet"] button[data-valeur="tableaux"]');
        await calmeBib(g);
        const pt1 = await vueEnr();
        // (refonte du 01/12/2026, le harnais SUIT : la case écrit la paire dans l'ordre de l'en-tête, chaque cote légendée —
        //  « b_min 350 · a 53 » ; elle écrivait « 53 » puis « ≥ 350 »)
        verif(`bibliothèque ${nomF} · enrobages · poteau : « Tableaux » allume la case 350/53 du tableau 5.2a (b_min 350 puis a 53, légendées), la même valeur, l'adresse suit (onglet=tableaux)`,
          pt1.cur === 'bmin350a53' && pt1.v === '35mm' && pt1.onglet === 'tableaux' && !pt1.deborde, JSON.stringify(pt1));
        await g.screenshot({ path: path.join(OUT, `site_bib_enrobages_poteau_tableaux_${nomF}.png`), fullPage: tel });
        await g.goto(`${BASE}/bibliotheque-beton?rubrique=enrobages&onglet=tableaux&element=voile&feu=R180&e=210&phi=20`);
        await attendreBib(g);
        const vt = await vueEnr();
        verif(`bibliothèque ${nomF} · enrobages · voile REI 180, μ_fi = 0,7, une face, e = 210 : la case 210/50 du tableau 5.4 allumée, c_nom = 50 − 10 = 40 mm (aucun étrier)`,
          vt.cur === 'emin210a50' && vt.v === '40mm' && !vt.deborde, JSON.stringify(vt));
        await g.click('.bib-barre .seg[data-param="onglet"] button[data-valeur="calcul"]');
        await calmeBib(g);
        const vc = await vueEnr();
        verif(`bibliothèque ${nomF} · enrobages · voile : « Calcul » — la coupe du voile dessinée (textes ≥ 6 px), c_nom allumé, l'adresse suit (onglet=calcul)${tel ? '' : ', le cadre tient'}`,
          vc.ligne === 'cnom' && vc.v === '40mm' && vc.dessin > 200 && vc.police >= 6 && vc.onglet === 'calcul' && (tel || !vc.defile), JSON.stringify(vc));
        await g.screenshot({ path: path.join(OUT, `site_bib_enrobages_voile_calcul_${nomF}.png`), fullPage: tel });
      }
      verif(`bibliothèque ${nomF} : aucune erreur JavaScript`, g.erreurs.length === 0, g.erreurs.join(' | ').slice(0, 300));
      await c.close();
    }

    // ---- la REFONTE du 01/12/2026 (docs/site/BIBLIOTHEQUES.md § 2.2, révision du 01/12/2026) : le TABLEAU choisit — la
    // commande qui le répétait quitte la barre —, la barre garde ce qui change le calcul, le périmètre, les unités ou la
    // recherche, le reste est dans « Options » / « Hypothèses » ; les données clés sont à côté du résultat ; au téléphone, le
    // détail est sous la ligne choisie. Aux formats PC 1440 × 900, tablette 1024 × 768 (au doigt), portrait 820 × 1180 (au
    // doigt), téléphone 390 × 844 et PC en thème sombre : les commandes retirées ne sont plus dans la barre, celles qu'on
    // garde y sont ; un clic (un doigt) dans le tableau règle la sélection, l'adresse et la bande ; la ligne, la colonne et
    // leur intersection s'allument — MESURÉES à l'écran (visibles, la case d'un autre fond que sa ligne) ; les anciennes
    // adresses rouvrent la même sélection ; les lignes de la recette (§ 6 de la demande) donnent leurs valeurs.
    const FORMATS_REFONTE = [['pc', 1440, 900, false, false, false], ['tablette', 1024, 768, false, true, false], ['portrait', 820, 1180, false, true, false],
      ['tel', 390, 844, true, true, false], ['pc sombre', 1440, 900, false, false, true]];
    const surSel = (o) => Object.entries(o).map(([k, v]) => `[data-sel*='${JSON.stringify(k)}: ${JSON.stringify(v)}']`).join('');
    for (const [nomF, w, h, mobile, doigt, sombre] of FORMATS_REFONTE) {
      const c = await b.newContext({ viewport: { width: w, height: h }, deviceScaleFactor: 2, isMobile: mobile, hasTouch: doigt });
      if (sombre) await c.addInitScript(() => { try { localStorage.setItem('stab.theme', 'dark'); } catch (e) { /* le thème du système */ } });
      const g = await c.newPage();
      g.erreurs = [];
      g.on('pageerror', (e) => g.erreurs.push(e.message));
      g.on('console', (m) => { if (m.type() === 'error') g.erreurs.push(m.text().slice(0, 300)); });
      const F = `refonte ${nomF}`, geste = doigt ? 'un doigt' : 'un clic';
      const choisir = async (s) => {
        const el = await g.$(s);
        if (!el) { verif(`${F} : l'élément « ${s} » existe`, false); return false; }
        await el.scrollIntoViewIfNeeded();
        if (doigt) await el.tap(); else await el.click();
        await calmeBib(g);
        return true;
      };
      const etat = () => g.evaluate(() => {
        const vis = (e) => !!e && e.checkVisibility({ visibilityProperty: true, opacityProperty: true });
        const cur = document.querySelector('#bib-tableau .cur'), tr = cur && cur.closest('tr'), table = cur && cur.closest('table');
        const fond = (e) => (e ? getComputedStyle(e).backgroundColor : null);
        const voisine = tr && [...tr.cells].find((x) => x !== cur && x.tagName === 'TD' && !x.classList.contains('col'));
        const det = document.querySelector('#bib-tableau tr.bib-det');
        const opt = document.querySelector('#bib-barre details.bib-opt');
        return { q: Object.fromEntries(new URLSearchParams(location.search).entries()), v: ((document.querySelector('.bib-val') || {}).textContent || '').replace(/\s/g, ''),
          barre: [...document.querySelectorAll('#bib-barre [data-param]')].filter(vis).map((x) => x.dataset.param),
          barreTout: [...document.querySelectorAll('#bib-barre [data-param]')].map((x) => x.dataset.param),
          cur: cur ? cur.textContent.replace(/\s/g, '') : null, curVu: vis(cur), ligne: !!(tr && tr.classList.contains('on') && vis(tr)),
          colTh: table ? [...table.querySelectorAll('thead th.on')].filter(vis).length : 0, colTd: table ? table.querySelectorAll('tbody td.col').length : 0,
          distincte: !!cur && !!voisine && fond(cur) !== fond(voisine) && fond(voisine) !== fond(document.querySelector('#bib-tableau tbody tr:not(.on) td:not(.col)')),
          detail: det ? { vu: vis(det), apresLigne: det.previousElementSibling === tr, texte: det.textContent.replace(/\s+/g, ' ').trim().slice(0, 140) } : null,
          cles: [...document.querySelectorAll('#bib-bande .bib-cle')].filter(vis).map((x) => x.textContent.replace(/\s+/g, ' ').trim()),
          src: document.getElementById('bib-sources').textContent, bande: document.getElementById('bib-bande').textContent.replace(/\s+/g, ' '),
          opt: opt ? { ouvert: opt.open, n: (opt.querySelector('.bib-opt-n') || {}).textContent || '', champs: [...opt.querySelectorAll('[data-param]')].filter(vis).map((x) => x.dataset.param) } : null,
          deborde: document.documentElement.scrollWidth > innerWidth };
      });
      const allume = (e) => e.curVu && e.ligne && e.colTh >= 1 && e.distincte;
      const detailOk = (e, re) => (mobile ? !!e.detail && e.detail.vu && e.detail.apresLigne && re.test(e.detail.texte) : !e.detail || !e.detail.vu);
      const DIT_DETAIL = mobile ? 'le détail sous la ligne choisie, visible' : 'pas de ligne de détail (la bande est à côté du tableau)';
      // le NOM d'un groupe de la barre reste sur la ligne de son premier champ (B._groupe_lie) — MESURÉ : un nom seul au bout
      // d'une ligne, ses champs sur la suivante, se voyait à PC 1 440 (« Environnement », « Efforts ») et en portrait 820
      // (« Lecture », « Armatures », « Feu ») le 01/12/2026 ; au téléphone, le nom a sa propre ligne (voulu : pas de contrôle)
      const groupes = { n: 0, seuls: [] };
      const noterGroupes = async (ou) => {
        const r = await g.evaluate(() => {
          const vis = (e) => !!e && e.checkVisibility({ visibilityProperty: true, opacityProperty: true });
          const t = [...document.querySelectorAll('#bib-barre .bib-gr-t')].filter(vis);
          return { n: t.length, seuls: t.filter((x) => { let s = x.nextElementSibling; while (s && !vis(s)) s = s.nextElementSibling;
            return !s || s.getBoundingClientRect().top >= x.getBoundingClientRect().bottom - 1; }).map((x) => x.textContent.trim()) };
        });
        groupes.n += r.n;
        groupes.seuls.push(...r.seuls.map((x) => `${ou} : ${x}`));
      };
      // ---- Bétons
      await g.goto(`${BASE}/bibliotheque-beton?rubrique=betons`);
      await attendreBib(g);
      let e = await etat();
      verif(`${F} · bétons : plus de menu des classes dans la barre ; « EN 1992-1-1 / Méthode du bureau », α_cc et γ_c y restent`,
        !e.barreTout.includes('classe') && ['groupe', 'alpha_cc', 'gamma_c'].every((k) => e.barre.includes(k)) && !e.deborde, JSON.stringify(e.barre));
      await choisir(`#bib-tableau td${surSel({ classe: 'C35/45', grandeur: 'Ecm' })}`);
      e = await etat();
      verif(`${F} · bétons : ${geste} sur la case [C35/45 ; E_cm] choisit la classe ET la valeur (34 GPa, nommée, « calculée »), l'adresse suit ; la ligne, la colonne et leur intersection s'allument ; ${DIT_DETAIL}`,
        e.q.classe === 'C35/45' && e.q.grandeur === 'Ecm' && e.v === '34GPa' && /calculée/.test(e.bande) && allume(e) && e.colTd >= 13 && detailOk(e, /34/), JSON.stringify(e));
      await g.screenshot({ path: path.join(OUT, `site_refonte_betons_${nomF.replace(' ', '_')}.png`), fullPage: mobile });
      if (mobile) {
        await choisir('#bib-tableau tr.bib-det [data-pourquoi]');
        const pq = await g.evaluate(() => { const p = document.getElementById('bib-pourquoi'); return !p.hidden && p.checkVisibility() && /calculée ·/.test(p.textContent); });
        verif(`${F} · bétons : « Détail », sous la ligne choisie, ouvre la fiche de la classe — chaque valeur nommée avec sa base (tabulée, calculée, historique)`, pq);
        await choisir('#bib-pourquoi [data-fermer-pourquoi]');
      }
      await choisir(`#bib-tableau td${surSel({ classe: 'C30/37', grandeur: 'fcd' })}`);
      e = await etat();
      verif(`${F} · bétons (recette) : la case f_cd de C30/37 donne 20,0 MPa (α_cc = 1, γ_c = 1,5), la case allumée`,
        e.q.classe === 'C30/37' && e.v === '20,0MPa' && e.q.alpha_cc === '1' && e.q.gamma_c === '1.5' && e.cur === '20,0' && allume(e), JSON.stringify(e));
      if (!doigt) {
        // au CLAVIER : un seul arrêt de tabulation dans le tableau (la case choisie), une flèche à gauche (n), une vers le bas
        // (C35/45), Entrée choisit — la classe ET la valeur, comme un clic ; le focus reste sur la case choisie
        const arrets = await g.$$eval('#bib-tableau table.bib-tab [tabindex="0"]', (x) => x.length);
        await g.focus('#bib-tableau td.cur');
        await g.keyboard.press('ArrowLeft');
        await g.keyboard.press('ArrowDown');
        await g.keyboard.press('Enter');
        await calmeBib(g);
        e = await etat();
        const focus = await g.evaluate(() => document.activeElement && document.activeElement.matches('#bib-tableau td.cur'));
        verif(`${F} · bétons : au clavier — un seul arrêt de tabulation dans le tableau ; ← puis ↓ puis Entrée choisissent [C35/45 ; n] (2,00), le focus reste sur la case choisie`,
          arrets === 1 && e.q.classe === 'C35/45' && e.q.grandeur === 'n' && e.v === '2,00' && e.cur === '2,00' && focus, JSON.stringify({ arrets, q: e.q, v: e.v, focus }));
        await choisir(`#bib-tableau td${surSel({ classe: 'C30/37', grandeur: 'fcd' })}`);
      }
      await choisir('#bib-barre .seg[data-param="alpha_cc"] button[data-valeur="0.85"]');
      e = await etat();
      verif(`${F} · bétons : α_cc = 0,85 → 17,0 MPa, la sélection C30/37 · f_cd demeure`, e.v === '17,0MPa' && e.q.classe === 'C30/37' && e.q.grandeur === 'fcd' && e.cur === '17,0', JSON.stringify(e));
      await choisir('#bib-barre .seg[data-param="groupe"] button[data-valeur="bureau"]');
      e = await etat();
      verif(`${F} · bétons : « Méthode du bureau » — α_cc et γ_c quittent la barre (ils n'y changent rien), C30/37 reste choisie, une valeur historique (ELS) en bande`,
        !e.barre.includes('alpha_cc') && !e.barre.includes('gamma_c') && e.q.classe === 'C30/37' && e.ligne && /historique/.test(e.bande) && /ELS/.test(e.bande), JSON.stringify(e));
      await choisir('#bib-barre .seg[data-param="groupe"] button[data-valeur="ec2"]');
      e = await etat();
      verif(`${F} · bétons : retour à l'EN 1992-1-1 — α_cc = 0,85 retrouvé (17,0 MPa), le choix n'est pas perdu`, e.v === '17,0MPa' && e.barre.includes('alpha_cc') && e.q.classe === 'C30/37', JSON.stringify(e));
      // ---- Aciers : l'ANCIENNE adresse d'un treillis
      await g.goto(`${BASE}/bibliotheque-beton?rubrique=aciers&nuance=B500B&gamma_s=1.15&vue=treillis&treillis=10%2F10%2F100%2F100`);
      await attendreBib(g);
      e = await etat();
      verif(`${F} · aciers (recette, ancienne adresse) : le treillis 10/10/100/100 s'ouvre, A_s = 785 mm²/m dans les deux sens, sa masse, sa source ; ni « Nuance », ni γ_s, ni menu « Treillis » dans la barre`,
        e.v === '785mm²/m' && e.ligne && e.barre.join() === 'vue' && e.cles.some((x) => /785/.test(x) && /répartition/.test(x)) && e.cles.some((x) => /12,33/.test(x))
        && /Treillis soudés courants/.test(e.src) && detailOk(e, /785/), JSON.stringify(e));
      await choisir('#bib-barre .seg[data-param="vue"] button[data-valeur="nuances"]');
      await choisir(`#bib-tableau td${surSel({ nuance: 'B400C', grandeur: 'fyd' })}`);
      e = await etat();
      verif(`${F} · aciers : « Nuances » — γ_s revient dans la barre ; ${geste} sur [B400C ; f_yd] → 347,8 MPa ; la ligne, la colonne, l'intersection`,
        e.barre.includes('gamma_s') && !e.barreTout.includes('nuance') && e.v === '347,8MPa' && e.q.nuance === 'B400C' && allume(e), JSON.stringify(e));
      await choisir('#bib-barre .seg[data-param="vue"] button[data-valeur="treillis"]');
      e = await etat();
      verif(`${F} · aciers : retour aux treillis — le même treillis (10/10/100/100) et sa colonne, la nuance gardée dans l'adresse`, e.v === '785mm²/m' && e.q.nuance === 'B400C', JSON.stringify(e.q));
      // ---- Sections
      await g.goto(`${BASE}/bibliotheque-beton?rubrique=sections`);
      await attendreBib(g);
      e = await etat();
      verif(`${F} · sections : plus de menus Ø ni Espacement ; « Barres / Par mètre », A_s requis et la saisie du nombre restent`,
        !e.barreTout.includes('d') && ['mode', 'As_req', 'n'].every((k) => e.barre.includes(k)), JSON.stringify(e.barre));
      await choisir(`#bib-tableau td${surSel({ d: 16, n: 3 })}`);
      e = await etat();
      verif(`${F} · sections (recette) : ${geste} sur [Ø 16 ; 3] → 603 mm², la case et la bande concordent, la masse en kg/m à côté`,
        e.v === '603mm²' && e.cur === '603' && e.q.d === '16' && e.q.n === '3' && allume(e) && e.cles.some((x) => /kg\/m/.test(x)) && detailOk(e, /603/), JSON.stringify(e));
      await choisir('#bib-barre .seg[data-param="mode"] button[data-valeur="nappe"]');
      await choisir(`#bib-tableau td${surSel({ d: 12, espacement: 'e15' })}`);
      e = await etat();
      verif(`${F} · sections (recette) : par mètre, [Ø 12 ; 15 cm] → 754 mm²/m`, e.v === '754mm²/m' && e.cur === '754' && allume(e), JSON.stringify(e));
      await g.fill('#bib-barre input[data-param="espacement"]', '16,7');
      await g.press('#bib-barre input[data-param="espacement"]', 'Enter');
      await calmeBib(g);
      e = await etat();
      verif(`${F} · sections : un espacement hors du tableau (16,7 cm, que le moteur calcule) → 677 mm²/m, aucune case allumée, la ligne Ø 12 gardée, l'adresse dit 16.7`,
        e.v === '677mm²/m' && e.cur === null && e.q.espacement === '16.7' && /hors|tableau du bureau/.test(e.bande), JSON.stringify(e));
      await g.goto(`${BASE}/bibliotheque-beton?rubrique=sections&mode=nappe&d=10&espacement=e15`);
      await attendreBib(g);
      e = await etat();
      verif(`${F} · sections : l'ancienne adresse (espacement=e15, la clé de colonne) rouvre [Ø 10 ; 15 cm] → 524 mm²/m`, e.v === '524mm²/m' && e.cur === '524', JSON.stringify(e));
      // ---- Enrobages : tableaux puis calcul (recette)
      await g.goto(`${BASE}/bibliotheque-beton?rubrique=enrobages&onglet=tableaux`);
      await attendreBib(g);
      e = await etat();
      await noterGroupes('enrobages · Durabilité');
      verif(`${F} · enrobages · Durabilité : près de la table, les seuls choix qui changent sa lecture (exposition, classe structurale)`,
        e.barre.join() === 'onglet,vue,exposition,classe_structurale', JSON.stringify(e.barre));
      await choisir(`#bib-tableau td${surSel({ classe_structurale: 'S5', exposition: 'XD1' })}`);
      e = await etat();
      verif(`${F} · enrobages · Durabilité : ${geste} sur [S5 ; XD1/XS1] impose S5 et l'exposition, la case allumée (40 mm), l'adresse suit`,
        e.q.classe_structurale === 'S5' && e.q.exposition === 'XD1' && e.cur === '40' && allume(e) && detailOk(e, /S5/), JSON.stringify(e));
      await choisir('#bib-barre .seg[data-param="vue"] button[data-valeur="feu"]');
      e = await etat();
      await noterGroupes('enrobages · Feu');
      verif(`${F} · enrobages · Feu : près de la table, le type d'élément et les appuis seulement`, e.barre.join() === 'onglet,vue,element,appuis', JSON.stringify(e.barre));
      await choisir(`#bib-tableau td${surSel({ feu: 'R30', appuis: 'simples', b: 80 })}`);
      e = await etat();
      const iB = e.cles.findIndex((x) => /^bmin ?80 ?mm/.test(x)), iA = e.cles.findIndex((x) => /^a ?25 ?mm/.test(x));
      verif(`${F} · enrobages · Feu (recette) : poutre sur appuis simples, R 30, combinaison 1 — la case écrit b_min 80 puis a 25 (légendées), la bande aussi, dans cet ordre`,
        e.cur === 'bmin80a25' && e.q.feu === 'R30' && e.q.b === '80' && iB >= 0 && iA === iB + 1 && allume(e), JSON.stringify(e));
      await g.screenshot({ path: path.join(OUT, `site_refonte_enrobages_feu_${nomF.replace(' ', '_')}.png`), fullPage: mobile });
      await choisir('#bib-barre .seg[data-param="onglet"] button[data-valeur="calcul"]');
      e = await etat();
      await noterGroupes('enrobages · Calcul');
      const dessin = await g.evaluate(() => { const s = document.querySelector('#bib-tableau .bib-calc svg'); return !!s && s.checkVisibility() && s.getBoundingClientRect().width > 150; });
      verif(`${F} · enrobages · Calcul : le type, les appuis et la durée gardés (poutre, simples, R 30) ; les hypothèses secondaires repliées dans « Hypothèses » ; le schéma et le résultat visibles`,
        e.q.element === 'poutre' && e.q.appuis === 'simples' && e.q.feu === 'R30' && e.q.classe_structurale === 'S5' && e.barre.includes('feu') && e.barre.includes('appuis')
        && !!e.opt && !e.opt.ouvert && e.opt.n === '1' && !e.barre.includes('dg') && !e.barre.includes('delta_dev') && dessin && /\d/.test(e.v), JSON.stringify({ e, dessin }));
      await choisir('#bib-barre details[data-garde="hypotheses"] > summary');
      await choisir('#bib-barre .seg[data-param="duree"] button[data-valeur="100"]');
      e = await etat();
      verif(`${F} · enrobages · Calcul : « Hypothèses » ouvert, la durée de 100 ans se règle, le menu reste ouvert et compte deux réglages`,
        !!e.opt && e.opt.ouvert && e.opt.n === '2' && e.q.duree === '100' && e.opt.champs.includes('dg'), JSON.stringify(e.opt));
      await g.screenshot({ path: path.join(OUT, `site_refonte_enrobages_hypotheses_${nomF.replace(' ', '_')}.png`), fullPage: mobile });
      // ---- Ancrages (recette)
      await g.goto(`${BASE}/bibliotheque-beton?rubrique=ancrages`);
      await attendreBib(g);
      e = await etat();
      verif(`${F} · ancrages (recette) : Ø 16 · C30/37 · B500 · bonnes · tendue · droite — la case allumée dit 580 retenus et 572 calculés, la bande aussi avec la règle d'arrondi ; ni Ø ni béton dans la barre ; c_d, σ_sd/f_yd, p et la barre soudée repliés dans « Options »`,
        e.cur === '580572calc.' && e.v === '580mm' && e.cles.some((x) => /572/.test(x)) && e.cles.some((x) => /cm supérieur/.test(x)) && allume(e)
        && !e.barreTout.includes('phi') && !e.barreTout.includes('classe') && ['grandeur', 'fyk', 'conditions', 'sollicitation', 'forme'].every((k) => e.barre.includes(k))
        && !!e.opt && !e.opt.ouvert && !e.barre.includes('taux') && detailOk(e, /580/), JSON.stringify(e));
      await choisir('#bib-barre details[data-garde="options"] > summary');
      await g.fill('#bib-barre input[data-param="taux"]', '0,5');
      await g.press('#bib-barre input[data-param="taux"]', 'Enter');
      await calmeBib(g);
      e = await etat();
      verif(`${F} · ancrages : « Options » — σ_sd/f_yd = 0,5 → 290 mm (le cas courant), le menu reste ouvert et compte un réglage ; la case du tableau garde 580`,
        e.v === '290mm' && e.opt.ouvert && e.opt.n === '1' && e.cur === '580572calc.', JSON.stringify(e));
      await choisir('#bib-barre .seg[data-param="grandeur"] button[data-valeur="l0"]');
      e = await etat();
      verif(`${F} · ancrages : le recouvrement l_0 reste à portée et garde ses options (σ_sd/f_yd = 0,5 dans l'adresse, « Options · 1 »), la part recouverte dans la barre`,
        e.q.grandeur === 'l0' && e.q.taux === '0.5' && e.opt.n === '1' && e.barre.includes('rho1'), JSON.stringify(e));
      await choisir('#bib-barre .seg[data-param="sollicitation"] button[data-valeur="compression"]');
      const grise = await g.$eval('#bib-barre .seg[data-param="forme"] button[data-valeur="courbe"]', (x) => x.disabled && /compression/.test(x.title));
      verif(`${F} · ancrages : barre comprimée — « crochet · coude » grisé avec sa raison (α1 = 1)`, grise);
      // ---- Hourdis : Gamme → SP 200 → SP 200-4X (recette)
      await g.goto(`${BASE}/bibliotheque-beton?rubrique=hourdis&vue=gamme`);
      await attendreBib(g);
      e = await etat();
      await noterGroupes('hourdis · Gamme');
      const fab = await g.evaluate(() => { const f = document.querySelector('#bib-barre .bib-fab'); return f && f.checkVisibility() ? f.textContent.replace(/\s+/g, ' ').trim() : null; });
      verif(`${F} · hourdis · Gamme : plus de menu « Profil » ; le fabricant unique nommé avec son édition, sans menu`,
        !e.barreTout.includes('profil') && !e.barreTout.includes('fabricant') && fab === 'Ergon édition 2018', JSON.stringify({ barre: e.barre, fab }));
      await choisir(`#bib-tableau td${surSel({ profil: 'SP 265', carac: 'Ix' })}`);
      e = await etat();
      verif(`${F} · hourdis · Gamme : ${geste} sur la ligne du SP 265 le choisit (I_x 1 467·10⁶ mm⁴)`, e.q.profil === 'SP 265' && e.v === '146710⁶mm⁴' && allume(e), JSON.stringify(e));
      await choisir(`#bib-tableau td${surSel({ profil: 'SP 200', carac: 'M_plage' })}`);
      e = await etat();
      verif(`${F} · hourdis · Gamme : la plage M_Rd du SP 200 (51–134 kN·m) se lit comme une PLAGE, pas une résistance`,
        e.q.profil === 'SP 200' && e.v === '51–134kN·m' && /plage, pas une résistance/.test(e.bande), JSON.stringify(e));
      await choisir('#bib-bande button[data-sel]');
      await choisir(`#bib-tableau td${surSel({ variante: 'SP 200-4X', grandeur: 'M_Rd' })}`);
      e = await etat();
      await noterGroupes('hourdis · Profil');
      const pastille = await g.$eval('#bib-barre .seg[data-param="profil"] button.on', (x) => x.textContent.trim()).catch(() => null);
      verif(`${F} · hourdis (recette) : « Variantes du SP 200 » ouvre la vue Profil ; SP 200-4X → M_Rd = 51 kN·m par élément, 42,5 kN·m/m à 1,2 m, sans couche — la valeur avec couche et la plage nommées à part ; le profil en pastille`,
        e.q.vue === 'profil' && e.q.profil === 'SP 200' && e.v === '51kN·m' && e.cles.some((x) => /42,5/.test(x) && /par mètre/.test(x)) && e.cles.some((x) => /avec couche/.test(x))
        && e.cles.some((x) => /plage/.test(x)) && /sans couche/.test(e.bande) && pastille === 'SP 200' && allume(e) && detailOk(e, /51/), JSON.stringify(e));
      await g.screenshot({ path: path.join(OUT, `site_refonte_hourdis_${nomF.replace(' ', '_')}.png`), fullPage: mobile });
      await choisir('#bib-barre .seg[data-param="profil"] button[data-valeur="SP 400"]');
      e = await etat();
      verif(`${F} · hourdis · Profil : la pastille SP 400 change de profil d'un geste (sa première variante, SP 400-5)`, e.q.profil === 'SP 400' && e.q.variante === 'SP 400-5', JSON.stringify(e.q));
      // ---- les anciennes adresses : la même rubrique et la même sélection après rechargement
      for (const [adr, attendu, quoi] of [
        ['?rubrique=betons&classe=C50%2F60&groupe=ec2&alpha_cc=0.85&gamma_c=1.2', (x) => x.v === '35,4MPa' && x.cur === '35,4' && x.ligne, 'bétons C50/60, α_cc 0,85, γ_c 1,2 → 35,4 MPa'],
        ['?rubrique=ancrages&grandeur=lbd&phi=25&classe=C40%2F50&fyk=500&conditions=bonnes', (x) => /^740/.test(x.cur) && x.v === '740mm', 'ancrages Ø 25 · C40/50 → 740 mm'],
        ['?rubrique=hourdis&fabricant=ergon_2018&vue=gamme&profil=SP+320', (x) => x.q.profil === 'SP 320' && x.ligne, 'hourdis, gamme, SP 320'],
        ['?rubrique=enrobages&vue=feu&feu=R60', (x) => x.q.onglet === 'tableaux' && x.q.vue === 'feu' && x.barre.join() === 'onglet,vue,element,appuis', 'enrobages « vue=feu » (d\'avant les onglets) → Tableaux · Feu'],
        ['?rubrique=aciers&nuance=B400C&gamma_s=1.5', (x) => x.v === '266,7MPa' && x.ligne, 'aciers B400C, γ_s 1,5 → 266,7 MPa']]) {
        await g.goto(`${BASE}/bibliotheque-beton${adr}`);
        await attendreBib(g);
        e = await etat();
        verif(`${F} · ancienne adresse : ${quoi} — la même rubrique, la même sélection`, attendu(e) && !e.deborde, JSON.stringify({ adr, q: e.q, v: e.v, cur: e.cur }));
      }
      if (!mobile) {
        verif(`${F} · barres : chaque nom de groupe (${groupes.n} vus : Lecture ; Élément, Armatures, Environnement, Feu ; Catalogue, Efforts) est sur la ligne de son premier champ, jamais seul au bout d'une ligne`,
          groupes.n >= 10 && !groupes.seuls.length, JSON.stringify(groupes));
      }
      // ---- les PICTOGRAMMES des rubriques (01/12/2026 : ceux du métier, api_web/icones.py) — chaque icône du menu des
      // bibliothèques Béton armé et Acier est DESSINÉE : sa taille lue à l'écran, son tracé non vide (getBBox, en unités de
      // la grille 24 × 24), son trait contrasté sur son fond (3:1 au moins, clair et sombre) ; la carte de l'accueil montre
      // les MÊMES dessins (une source) là où elle les montre : au-dessus de 1 360 px (en dessous, css/site.css liste ses
      // rubriques en texte, « · » entre elles)
      const pictos = (sel) => g.evaluate((s) => {
        const rgb = (c) => {
          const m = /^rgba?\(([^)]+)\)$/.exec(c), k = /^color\(srgb ([^)]+)\)$/.exec(c);
          if (m) { const v = m[1].split(/[\s,/]+/).filter(Boolean).map(Number); return [v[0] / 255, v[1] / 255, v[2] / 255, v.length > 3 ? v[3] : 1]; }
          if (k) { const v = k[1].split(/[\s/]+/).filter(Boolean).map(Number); return [v[0], v[1], v[2], v.length > 3 ? v[3] : 1]; }
          return [0, 0, 0, 0];
        };
        const lum = ([r, v, b]) => [r, v, b].map((x) => (x <= 0.04045 ? x / 12.92 : ((x + 0.055) / 1.055) ** 2.4)).reduce((a, x, i) => a + x * [0.2126, 0.7152, 0.0722][i], 0);
        const fond = (e) => { for (let x = e; x; x = x.parentElement) { const c = rgb(getComputedStyle(x).backgroundColor); if (c[3] > 0.5) return c; } return [1, 1, 1, 1]; };
        return [...document.querySelectorAll(s)].map((x) => {
          const r = x.getBoundingClientRect(), bb = x.getBBox(), t = rgb(getComputedStyle(x).stroke), f = fond(x);
          const [l1, l2] = [lum(t), lum(f)].sort((a, b) => b - a);
          return { vu: x.checkVisibility({ visibilityProperty: true, opacityProperty: true }), l: Math.round(r.width), h: Math.round(r.height),
            bl: Math.round(bb.width), bh: Math.round(bb.height), n: x.querySelectorAll('path, rect, circle, ellipse, line, polyline, polygon').length,
            contraste: t[3] > 0.5 ? Math.round(((l1 + 0.05) / (l2 + 0.05)) * 10) / 10 : 0, dessin: x.innerHTML };
        });
      }, sel);
      const dessine = (p, min) => p.vu && p.l >= min && p.h >= min && p.bl >= 8 && p.bh >= 8 && p.n >= 2 && p.contraste >= 3;
      const menus = {};
      // (01/12/2026, le harnais SUIT : la quatrième rubrique de l'Acier, « Barres », et son pictogramme de tige filetée)
      for (const [k, n] of [['beton', 6], ['acier', 4]]) {
        await g.goto(`${BASE}/bibliotheque-${k}`);
        await g.waitForFunction(() => { const x = document.getElementById('bib-corps'); return x && x.getAttribute('aria-busy') !== 'true' && document.querySelector('#bib-tableau table, #bib-tableau .bib-vide'); }, null, { timeout: 180000 });
        const p = await pictos('.bib-menu .bib-m svg.i');
        menus[k] = p.map((x) => x.dessin);
        verif(`${F} · pictogrammes : les ${n} icônes du menu de la Bibliothèque ${k === 'beton' ? 'Béton armé' : 'Acier'} sont dessinées — taille lue (≥ ${mobile ? 14 : 16} px), tracé non vide (≥ 8 × 8 sur 24), trait contrasté (≥ 3:1), toutes différentes`,
          p.length === n && p.every((x) => dessine(x, mobile ? 14 : 16)) && new Set(menus[k]).size === n,
          JSON.stringify(p.map(({ dessin, ...x }) => x)));
        await g.screenshot({ path: path.join(OUT, `site_refonte_pictos_${k}_${nomF.replace(' ', '_')}.png`), clip: await g.$eval('.bib-menu', (x) => { const r = x.getBoundingClientRect(); return { x: r.left, y: r.top, width: Math.min(r.width, innerWidth - r.left), height: Math.min(r.height, innerHeight - r.top) }; }) });
      }
      if (w > 1360) {
        await g.goto(`${BASE}/index.html`);
        await g.waitForTimeout(300);
        const cb = await pictos('.tile.biblio[data-bibliotheque="beton"] .bib-r svg.i'), ca = await pictos('.tile.biblio[data-bibliotheque="acier"] .bib-r svg.i');
        verif(`${F} · pictogrammes : la carte de l'accueil montre les MÊMES dessins que les menus (Béton armé : 6, Acier : 4), chacun dessiné (≥ 12 px, tracé non vide, contrasté)`,
          cb.length === 6 && ca.length === 4 && [...cb, ...ca].every((x) => dessine(x, 12))
          && cb.map((x) => x.dessin).join('|') === menus.beton.join('|') && ca.map((x) => x.dessin).join('|') === menus.acier.join('|'),
          JSON.stringify([...cb, ...ca].map(({ dessin, ...x }) => x)));
        await g.screenshot({ path: path.join(OUT, `site_refonte_pictos_accueil_${nomF.replace(' ', '_')}.png`), clip: await g.$eval('.tile.biblio[data-bibliotheque="beton"]', (x) => { const r = x.getBoundingClientRect(); return { x: r.left, y: Math.max(0, r.top), width: r.width, height: Math.min(r.height, innerHeight - Math.max(0, r.top)) }; }) });
      }
      verif(`${F} : aucune erreur JavaScript`, g.erreurs.length === 0, g.erreurs.join(' | ').slice(0, 300));
      await c.close();
    }

    // ---- la Bibliothèque ACIER (BIB5, api_web/biblio_acier.py), aux mêmes quatre formats. « Nuances » et « Boulons » sont
    // de petits tableaux : ils se voient d'un coup (PC, tablette). « Profilés » est le catalogue entier (des centaines de
    // lignes) : son tableau DÉFILE dans son cadre — mesuré : le cadre et la bande restent dans l'écran, l'en-tête et la
    // colonne des noms restent posés quand on fait défiler.
    // Refonte des Profilés du 01/12/2026 (api_web/biblio_profils.py, docs/site/BIBLIOTHEQUES.md § 2.3) — le harnais SUIT
    // (les filtres sont dans le menu « Filtres », les colonnes et le tri dans « Affichage », une pastille de famille dit
    // son nombre au survol) et MESURE, à chaque format : la barre compacte (au plus deux lignes au PC) ; HEA 100 cherché
    // puis cliqué, l'aperçu À CÔTÉ du tableau (PC, tablette en paysage) ou dessous (portrait) avec la section cotée
    // h 96 · b 100 · t_w 5 · t_f 8 · r 12 LISIBLE (textes ≥ 9 px) et dans l'écran, au téléphone la bande compacte au bas de
    // l'écran puis la fiche plein écran ; « Agrandir la fiche » puis la fermer : la ligne, le tri, le filtre, le défilement
    // du tableau et de la page restent, le focus revient au bouton ; le clavier (un arrêt, les flèches, Entrée, Échap) ;
    // un U, une cornière, un tube rectangulaire et un rond, les cinq IPE 750 (cinq sections distinctes, chacune à sa hauteur
    // exacte) ; une ancienne adresse rechargée. Enfin, une ANCIENNE note du Catalogue des profilés (masqué) s'ouvre encore.
    // (01/12/2026, le harnais SUIT : la quatrième rubrique, « Barres » — sa partie propre plus bas)
    const RUBRIQUES_ACIER = ['profils', 'nuances', 'boulons', 'barres'];
    const tableauProfils = (pg) => pg.evaluate(() => {
      const c = document.getElementById('bib-tableau'), r = c.getBoundingClientRect();
      const avant = c.scrollTop;
      c.scrollTop = c.scrollHeight;
      const th = c.querySelector('thead th.nm').getBoundingClientRect(), nom = c.querySelector('tbody tr:last-child th.nm');
      const rn = nom ? nom.getBoundingClientRect() : null;
      const o = { defile: c.scrollHeight > c.clientHeight + 1, lignes: c.querySelectorAll('tbody tr').length, descendu: c.scrollTop > 0,
        entete: th.top >= r.top - 1 && th.bottom <= r.bottom + 1, nomPose: !!rn && rn.left >= r.left - 1 && rn.right <= r.right + 1 };
      c.scrollTop = avant;
      return o;
    });
    // l'aperçu du profilé choisi, CE QUE L'ŒIL VOIT : sa place (à côté du tableau, dessous, ou bande compacte au bas de
    // l'écran), dans l'écran ; le nom ; les textes VISIBLES de son dessin et leur taille ; la ligne des dimensions
    const apercu = (pg, ident = 'bib_apr', racine = '#bib-bande') => pg.evaluate(([ident, racine]) => {
      const vu = (e) => !!e && e.checkVisibility({ visibilityProperty: true, opacityProperty: true });
      const R = (e) => e.getBoundingClientRect();
      const b = document.querySelector(racine), t = document.getElementById('bib-tableau');
      const rb = R(b), rt = R(t);
      const svg = b.querySelector(`svg#${ident}`);
      const textes = svg && vu(svg) ? [...svg.querySelectorAll('text')].filter(vu) : [];
      const net = (e) => e.textContent.replace(/\s+/g, '');
      const tailles = textes.map((e) => R(e).height);
      const rs = svg ? R(svg) : null;
      // la ligne « le plus léger » (un filtre posé) : sa hauteur, son étoile sur la ligne de sa phrase, « Ouvrir … » visible
      const lg = b.querySelector('.bib-pf > .bib-leger'), et = lg?.querySelector('.mk'), ph = lg?.querySelector(':scope > span');
      const leger = lg && vu(lg) ? { haut: Math.round(R(lg).height), dansEcran: R(lg).top >= -1 && R(lg).bottom <= innerHeight + 1,
        etoileSeule: !!et && !!ph && !(R(et).top < R(ph).bottom && R(ph).top < R(et).bottom), ouvrir: vu(lg.querySelector('button[data-sel]')) ? lg.querySelector('button[data-sel]').textContent.trim() : null } : null;
      return { nom: (b.querySelector('.bib-val')?.firstChild?.textContent || '').trim(), cotes: textes.map(net), min: tailles.length ? Math.min(...tailles) : 0, leger,
        dessin: rs ? [Math.round(rs.width), Math.round(rs.height)] : null, dessinDansEcran: !!rs && rs.top >= -1 && rs.bottom <= innerHeight + 1 && rs.right <= innerWidth + 1,
        // sous le nom : la norme et la série (dans la fiche, son sous-titre) ; « doublon » : une ligne des dimensions (retirée
        // le 01/12/2026 à la demande du propriétaire — le dessin coté et la fiche les donnent) ou le libellé d'une famille
        tete: (b.querySelector('.bib-pf-f, .bib-pq-h > div > span')?.textContent || '').trim(),
        doublon: !!b.querySelector('.bib-pf-d, .bib-pq-leg') || /Poutrelles|Profilés U|Cornières|Tubes/.test(b.querySelector('.bib-pf-f, .bib-pq-h > div > span')?.textContent || ''),
        aCote: rb.left >= rt.right - 1 && rb.top < rt.bottom, dessous: rb.top >= rt.bottom - 1,
        bas: Math.round(innerHeight - rb.bottom), haut: Math.round(rb.height), dansEcran: rb.top >= -1 && rb.bottom <= innerHeight + 1 && rb.right <= innerWidth + 1,
        bouton: vu(b.querySelector('[data-pourquoi]')) };
    }, [ident, racine]);
    const etatProfils = (pg) => pg.evaluate(() => {
      const t = document.getElementById('bib-tableau');
      const q = new URLSearchParams(location.search);
      return { on: document.querySelector('#bib-tableau tr.on th.nm')?.textContent.trim(), haut: Math.round(t.scrollTop), gauche: Math.round(t.scrollLeft),
        page: Math.round(scrollY), tri: q.get('tri'), ordre: q.get('ordre'), f1: q.get('f1'), min1: q.get('min1'), profil: q.get('profil'),
        actif: document.activeElement ? (document.activeElement.dataset.sel || document.activeElement.getAttribute('aria-label') || document.activeElement.tagName) : null };
    });
    const chercher = async (pg, texte) => {
      await pg.fill('#bib-barre input[data-param="recherche"]', texte);
      await pg.press('#bib-barre input[data-param="recherche"]', 'Enter');
      await calmeBib(pg);
    };
    const choisirLigne = async (pg, nom) => {
      await pg.click(`#bib-tableau tr[data-sel='{"profil": "${nom}"}'] th.nm`);
      await calmeBib(pg);
    };
    const ouvrirFiche = async (pg) => { await pg.click('#bib-bande [data-pourquoi]'); await pg.waitForTimeout(160); };
    for (const [nomF, w, h, tel] of FORMATS_BIB) {
      const c = await b.newContext({ viewport: { width: w, height: h }, deviceScaleFactor: 2, isMobile: tel, hasTouch: tel });
      const g = await c.newPage();
      g.erreurs = [];
      g.on('pageerror', (e) => g.erreurs.push(e.message));
      g.on('console', (m) => { if (m.type() === 'error') g.erreurs.push(m.text().slice(0, 300)); });
      await g.goto(`${BASE}/bibliotheque-acier`);
      await attendreBib(g);
      for (const r of RUBRIQUES_ACIER) {
        await g.click(`.bib-m[data-rubrique="${r}"]`);
        await calmeBib(g);
        const m = await mesureBib(g);
        const url = new URL(g.url());
        verif(`bibliothèque acier ${nomF} · ${r} : la rubrique s'ouvre, son titre et son adresse (?rubrique=${r})`, m.titre.length > 3 && url.searchParams.get('rubrique') === r, `${m.titre} · ${url.search}`);
        verif(`bibliothèque acier ${nomF} · ${r} : rien ne déborde, aucun nom coupé`, !m.deborde && !m.coupes.length, m.coupes.join(', '));
        if (r === 'profils') {
          const t = await tableauProfils(g);
          verif(`bibliothèque acier ${nomF} · profils : le tableau des profilés (${t.lignes} lignes) défile DANS son cadre, l'en-tête et les noms restent posés ; ${tel ? 'le cadre est dans la page' : 'le cadre et la bande restent dans l\'écran'}`,
            // (la liste par défaut, depuis le 01/12/2026 : IPE, HEA, HEB et UPN cochées — 89 profilés)
            t.defile && t.descendu && t.lignes >= 80 && t.entete && t.nomPose && (tel ? m.cadre[1] > 120 : (m.cadreDansEcran && m.bandeVisible)), JSON.stringify({ t, m }));
          // la barre compacte : sa hauteur, ses deux menus fermés, la recherche visible
          const bc = await g.evaluate(() => { const br = document.getElementById('bib-barre').getBoundingClientRect();
            return { haut: Math.round(br.height), menus: [...document.querySelectorAll('#bib-barre details[data-garde]')].map((d) => [d.dataset.garde, d.open]),
              recherche: document.querySelector('#bib-barre input[data-param="recherche"]').checkVisibility() }; });
          const plafond = { pc: 75, tablette: 140, portrait: 165, tel: 160 }[nomF];      // (mesuré le 01/12/2026 : 60, 127, 150, 134 px)
          verif(`bibliothèque acier ${nomF} · profils : la barre est COMPACTE (${bc.haut} px ≤ ${plafond}) — la recherche, « Filtres » et « Affichage » fermés, les familles`,
            bc.haut <= plafond && bc.recherche && JSON.stringify(bc.menus) === '[["filtres",false],["affichage",false]]', JSON.stringify(bc));
          // (retour du propriétaire, 01/12/2026) les familles cochées à l'ouverture, et la colonne « Famille » masquée
          const fd = await g.evaluate(() => ({ allumees: [...document.querySelectorAll('#bib-barre .bib-puces button[aria-pressed="true"] .bib-pt')].map((x) => x.textContent.trim()),
            famille: !!document.querySelector('#bib-tableau th.fa, #bib-tableau td.fa'), q: new URLSearchParams(location.search).get('familles') }));
          verif(`bibliothèque acier ${nomF} · profils : à l'ouverture, IPE, HEA, HEB et UPN seulement sont cochées (pastilles, adresse) ; la colonne « Famille » est masquée (le nom dit la famille)`,
            JSON.stringify([...fd.allumees].sort()) === '["HEA","HEB","IPE","UPN"]' && fd.q === 'IPE,HEA,HEB,UPN' && !fd.famille, JSON.stringify(fd));
          if (tel) {
            // la liste longue (200 lignes) : la bande compacte de l'aperçu RESTE au bas de l'écran, au-dessus de la barre du
            // bas, la page en haut comme descendue — on choisit plus bas sans perdre le profilé de vue
            await g.evaluate(() => scrollTo(0, 0));
            const s0 = await apercu(g);
            await g.evaluate(() => scrollTo(0, 160));
            const s1 = await apercu(g);
            verif(`bibliothèque acier tel · profils : avec la liste par défaut (${t.lignes} lignes), la bande compacte se voit ENTIÈRE sans descendre le tableau, au-dessus de la barre du bas, `
              + 'page en haut et page descendue — le nom, la masse, la norme (ni la famille, ni la ligne des dimensions)',
              [s0, s1].every((s) => s.dansEcran && s.bas >= 50 && s.haut <= 110 && s.bouton && /^EN 10365/.test(s.tete) && !s.doublon), JSON.stringify({ s0, s1 }));
            await g.evaluate(() => scrollTo(0, 0));
          }
        } else if ((r === 'boulons' && !tel) || (r === 'barres' && nomF === 'pc')) {
          // (01/12/2026, le harnais SUIT : la matrice a sa FICHE à côté — les deux vues, les valeurs, l'outil —, que le
          //  cadre fait défiler quand elle est plus haute que lui ; la matrice, elle, se voit d'un coup, posée.
          //  « Barres » : la matrice des tiges, 13 lignes, au PC ; à la tablette elle défile avec sa fiche — sa partie)
          const mat = await g.evaluate(() => { const c = document.getElementById('bib-tableau').getBoundingClientRect(), t = document.querySelector('#bib-tableau .bbl-mat')?.getBoundingClientRect();
            return t ? [t.top >= c.top - 1, t.bottom <= c.bottom + 1, t.left >= c.left - 1, t.right <= c.right + 1] : null; });
          // (02/12/2026, le harnais SUIT : « Barres » n'a plus de bande — la fiche porte la valeur —, et sa matrice défile
          //  SEULE dans sa colonne quand le cadre est large)
          verif(`bibliothèque acier ${nomF} · ${r} : la matrice diamètre × classe se voit d'un coup dans son cadre, qui tient dans l'écran `
            + (r === 'barres' ? 'sans bande (la fiche, à côté, porte la valeur)' : 'avec la bande (la fiche défile à côté)'),
            !!mat && mat.every(Boolean) && !m.defileX && m.cadreDansEcran && (r === 'barres' ? m.sansBande : m.bandeVisible), JSON.stringify({ mat, m }));
        } else if (r === 'barres' && !tel) {
          verif(`bibliothèque acier ${nomF} · barres : la matrice ne déborde pas en largeur, le cadre tient dans l'écran, sans bande (la fiche porte la valeur)`,
            !m.defileX && m.cadreDansEcran && m.sansBande, JSON.stringify(m));
        } else if (!tel) {
          verif(`bibliothèque acier ${nomF} · ${r} : le tableau se voit d'un coup (son cadre ne défile pas) et tient dans l'écran avec la bande`,
            !m.defileY && !m.defileX && m.cadreDansEcran && m.bandeVisible, JSON.stringify(m));
        } else {
          verif(`bibliothèque acier ${nomF} · ${r} : le cadre du tableau et la bande sont dans la page`, m.cadre[0] > 200 && m.cadre[1] > 120, JSON.stringify(m.cadre));
        }
        verif(`bibliothèque acier ${nomF} · ${r} : la case allumée est visible, la valeur retenue est écrite`, m.curVisible && /\d/.test(m.valeur || ''), JSON.stringify({ cur: m.curVisible, v: m.valeur }));
        await g.screenshot({ path: path.join(OUT, `site_bib_acier_${r}_${nomF}.png`) });
      }
      await g.click('.bib-m[data-rubrique="profils"]');
      await calmeBib(g);
      // ---- HEA 100 (la recette) : cherché, puis choisi d'un clic (d'un doigt au téléphone)
      await chercher(g, 'hea 100');
      const lignesHea = await g.$$eval('#bib-tableau tbody th.nm', (xs) => xs.map((x) => x.textContent.trim()));
      if (tel) await g.tap('#bib-tableau tr[data-sel=\'{"profil": "HEA 100"}\'] th.nm'); else await g.click('#bib-tableau tr[data-sel=\'{"profil": "HEA 100"}\'] th.nm');
      await calmeBib(g);
      const a1 = await apercu(g);
      const COTES_HEA = ['h=96', 'b=100', 'tw=5', 'tf=8', 'r=12'];
      // sous le nom de l'aperçu et de la fiche : la norme et la série (pas le libellé de la famille — 01/12/2026)
      const NORME_HEA = 'EN 10365:2017 (Euronorm 53-62) · série courante', NORME_IPE = 'EN 10365:2017 (Euronorm 19-57) · série courante';
      if (tel) {
        verif('bibliothèque acier tel · profils : « hea 100 » trouve HEA 100 ; un doigt le choisit — la bande compacte est dans l\'écran, au-dessus de la barre du bas, '
          + `le nom, « ${NORME_HEA} » (ni « Poutrelles HE A », ni la ligne des dimensions), « Fiche »`,
          lignesHea.includes('HEA 100') && a1.nom === 'HEA 100' && a1.dansEcran && a1.bas >= 50 && a1.haut <= 110 && a1.tete === NORME_HEA && !a1.doublon && a1.bouton,
          JSON.stringify({ lignesHea, a1 }));
        await ouvrirFiche(g);
        const f1 = await apercu(g, 'bib_sec', '#bib-pourquoi');
        const large = await g.$eval('#bib-pourquoi .bib-pq-c', (e) => Math.round(e.getBoundingClientRect().width));
        verif('bibliothèque acier tel · profils : « Fiche » ouvre la fiche PLEIN ÉCRAN, la section cotée h = 96, b = 100, t_w = 5, t_f = 8, r = 12 lisible (≥ 9 px)',
          large >= w - 2 && COTES_HEA.every((x) => f1.cotes.includes(x)) && f1.min >= 9 && f1.dessin && f1.dessin[0] > 250 && f1.tete === NORME_HEA && !f1.doublon,
          JSON.stringify({ large, f1 }));
        await g.screenshot({ path: path.join(OUT, 'site_bib_acier_fiche_tel.png') });
        await g.tap('#bib-pourquoi [data-fermer-pourquoi]');
        await g.waitForTimeout(120);
      } else {
        verif(`bibliothèque acier ${nomF} · profils : « hea 100 » trouve HEA 100 ; un clic l'ouvre — l'aperçu ${w >= 1100 ? 'À CÔTÉ du tableau' : 'SOUS le tableau'}, dans l'écran, `
          + `sa section cotée h = 96, b = 100, t_w = 5, t_f = 8, r = 12 LISIBLE (textes ≥ 9 px), « ${NORME_HEA} » sous le nom (ni la famille, ni la ligne des dimensions), « Agrandir la fiche »`,
          lignesHea.includes('HEA 100') && a1.nom === 'HEA 100' && (w >= 1100 ? a1.aCote : a1.dessous) && a1.dansEcran && a1.dessinDansEcran
          && COTES_HEA.every((x) => a1.cotes.includes(x)) && a1.min >= 9 && a1.tete === NORME_HEA && !a1.doublon && a1.bouton, JSON.stringify({ lignesHea, a1 }));
      }
      await g.screenshot({ path: path.join(OUT, `site_bib_acier_hea100_${nomF}.png`) });
      // ---- un filtre (le menu « Filtres ») et un tri (l'en-tête « Masse »), puis « Agrandir la fiche » et sa fermeture : tout reste
      await chercher(g, 'hea');
      await g.click('#bib-barre details[data-garde="filtres"] > summary');
      await g.selectOption('#bib-barre select[data-param="f1"]', 'Iy');
      await calmeBib(g);
      await g.fill('#bib-barre input[data-param="min1"]', '300');
      await g.press('#bib-barre input[data-param="min1"]', 'Enter');
      await calmeBib(g);
      const menuGarde = await g.$eval('#bib-barre details[data-garde="filtres"]', (d) => d.open);
      await g.keyboard.press('Escape');
      const pose = await g.$eval('#bib-barre .bib-pose', (e) => e.textContent.replace(/\s+/g, ' ').trim()).catch(() => '');
      await g.click('#bib-tableau thead th[data-sel*=\'"tri": "masse"\']');
      await calmeBib(g);
      await choisirLigne(g, 'HEA 300');
      // la ligne « le plus léger » qu'un filtre pose dans l'aperçu (ici HEA 100) : COMPACTE, son étoile sur la ligne de sa
      // phrase, « Ouvrir HEA 100 » à portée ; ET le dessin coté de l'aperçu garde sa taille — vu à l'œil le 01/12/2026 sur
      // la capture du PC : la règle commune des bibliothèques (.bib-leger { flex: 1 1 100 % }) faisait grandir cette ligne
      // dans la colonne de l'aperçu, le dessin tombait à ~85 px et la ligne s'étalait (au téléphone : l'étoile seule)
      const a2 = await apercu(g);
      // (≥ 1 100 px) quand la place manque, l'aperçu défile dans son cadre — le dessin ne descend pas sous 240 px — et
      // « Agrandir la fiche » reste épinglé au bas du cadre : en haut du cadre, le bouton se voit ; au bout, la ligne
      // « le plus léger » se voit (mesuré le 01/12/2026 à la tablette, sans ce plancher : dessin 122 px, cotes 5 px)
      const cadre = await g.evaluate(() => {
        const bd = document.getElementById('bib-bande'), lg = bd.querySelector('.bib-pf > .bib-leger'), ag = bd.querySelector('.bib-pf-ag');
        const dedans = (e) => { const r = e.getBoundingClientRect(), c = bd.getBoundingClientRect();
          return r.height > 0 && r.top >= Math.max(c.top, 0) - 1 && r.bottom <= Math.min(c.bottom, innerHeight) + 1; };
        const o = { defile: bd.scrollHeight > bd.clientHeight + 1, agrandirHaut: dedans(ag) };
        bd.scrollTop = bd.scrollHeight;
        o.legerBout = !!lg && dedans(lg);
        o.agrandirBout = dedans(ag);
        bd.scrollTop = 0;
        return o; });
      verif(`bibliothèque acier ${nomF} · profils : un filtre posé, la ligne « le plus léger » est COMPACTE (son étoile sur la ligne de sa phrase, « Ouvrir HEA 100 » `
        + `visible, ≤ 80 px) et ${tel ? 'la bande reste entière au bas de l\'écran (≤ 135 px)' : 'le dessin coté de l\'aperçu garde sa taille (≥ 60 % de celle sans filtre, cotes ≥ 9 px), « Agrandir la fiche » et la ligne se voient dans le cadre (qui défile si la place manque)'}`,
        !!a2.leger && !a2.leger.etoileSeule && a2.leger.ouvrir === 'Ouvrir HEA 100' && a2.leger.haut <= 80
        && (tel ? a2.leger.dansEcran && a2.dansEcran && a2.bas >= 50 && a2.haut <= 135
          : !!a2.dessin && !!a1.dessin && a2.dessin[1] >= 0.6 * a1.dessin[1] && a2.dessinDansEcran && a2.min >= 9 && cadre.agrandirHaut && cadre.legerBout && cadre.agrandirBout),
        JSON.stringify({ leger: a2.leger, dessin: a2.dessin, sansFiltre: a1.dessin, min: a2.min, cadre, haut: a2.haut, bas: a2.bas }));
      await g.screenshot({ path: path.join(OUT, `site_bib_acier_leger_${nomF}.png`) });
      await g.evaluate(() => { const t = document.getElementById('bib-tableau'); t.scrollTop = Math.min(120, t.scrollHeight - t.clientHeight); });
      const avant = await etatProfils(g);
      await ouvrirFiche(g);
      const fo = await g.evaluate(() => { const p = document.getElementById('bib-pourquoi'), s = p.querySelector('svg#bib_sec');
        return { ouvert: !p.hidden && p.checkVisibility(), dessin: s ? Math.round(s.getBoundingClientRect().width) : 0, props: p.querySelectorAll('.bib-fiche td.s').length,
          absentes: p.querySelectorAll('.bib-fiche tr.x').length, large: Math.round(p.querySelector('.bib-pq-c').getBoundingClientRect().width),
          sous: (p.querySelector('.bib-pq-h > div > span')?.textContent || '').trim(), doublon: !!p.querySelector('.bib-pq-leg') }; });
      await g.screenshot({ path: path.join(OUT, `site_bib_acier_fiche_${nomF}.png`) });
      if (tel) await g.tap('#bib-pourquoi [data-fermer-pourquoi]'); else await g.keyboard.press('Escape');
      await g.waitForTimeout(150);
      const apres = await etatProfils(g);
      verif(`bibliothèque acier ${nomF} · profils : un filtre I_y ≥ 300 cm⁴ (menu « Filtres », gardé ouvert, l'unité dite dans sa pastille), un tri par masse (l'en-tête) ; `
        + `« Agrandir la fiche » ouvre ${tel ? 'la fiche plein écran' : 'la fiche élargie'} (sous le nom la norme, le dessin sans ligne des dimensions, toutes les propriétés, les absentes dites), et sa fermeture `
        + 'garde la ligne, le tri, le filtre, le défilement du tableau et de la page',
        menuGarde && /Iy\s*≥\s*300\s*cm⁴/.test(pose) && fo.ouvert && fo.dessin > 250 && fo.props >= 20 && fo.absentes >= 1 && fo.large >= Math.min(w - 42, 1000)
        && fo.sous === NORME_HEA && !fo.doublon
        && avant.on === 'HEA 300' && apres.on === 'HEA 300' && apres.tri === 'masse' && apres.f1 === 'Iy' && apres.min1 === '300'
        && apres.haut === avant.haut && apres.gauche === avant.gauche && apres.page === avant.page, JSON.stringify({ menuGarde, pose, fo, avant, apres }));
      if (!tel) verif(`bibliothèque acier ${nomF} · profils : Échap referme la fiche et le focus revient à « Agrandir la fiche »`, apres.actif === 'Agrandir la fiche', apres.actif);
      // ---- le clavier : un arrêt de tabulation, les flèches de ligne en ligne, Entrée choisit, le focus reste sur la ligne
      if (!tel) {
        await g.focus('#bib-tableau tr[tabindex="0"]');
        await g.keyboard.press('ArrowDown');
        await g.keyboard.press('ArrowDown');
        const vise = await g.evaluate(() => document.activeElement.dataset.sel);
        await g.keyboard.press('Enter');
        await calmeBib(g);
        const k = await etatProfils(g);
        verif(`bibliothèque acier ${nomF} · profils : au clavier, deux flèches puis Entrée choisissent la ligne visée ; le focus y reste, l'aperçu la nomme`,
          vise && k.actif === vise && k.on === JSON.parse(vise).profil && (await apercu(g)).nom === k.on, JSON.stringify({ vise, k }));
      }
      // ---- un U, une cornière, un tube rectangulaire, un tube rond : leur dessin et leurs cotes
      const FAMILLES_ESSAI = [['UPN 200', 'UPE,UPN', ['h=200', 'b=75', 'tw=8,5', 'tf=11,5', 'r1=12', 'r2=6', 'G', 'S']],
        ['L 100x100x10', 'L', ['h=100', 'b=100', 't=10', 'r1=12', 'r2=6', 'u', 'v', 'G']],
        ['RHS 200x100x8', 'RHS', ['h=200', 'b=100', 't=8', 'rext=12', 'rint=8']], ['CHS 168.3x6.3', 'CHS', ['Ø168,3', 't=6,3']]];
      const rates = [];
      for (const [nom, fams, attendues] of FAMILLES_ESSAI) {
        await g.goto(`${BASE}/bibliotheque-acier?rubrique=profils&familles=${encodeURIComponent(fams)}&profil=${encodeURIComponent(nom)}`);
        await attendreBib(g);
        let a = await apercu(g);
        if (tel) { await ouvrirFiche(g); a = await apercu(g, 'bib_sec', '#bib-pourquoi'); }
        if (a.nom !== nom && !tel) rates.push([nom, 'nom', a.nom]);
        const manque = attendues.filter((x) => !a.cotes.includes(x));
        if (manque.length || a.min < 9) rates.push([nom, manque, a.min]);
        await g.screenshot({ path: path.join(OUT, `site_bib_acier_${nom.split(' ')[0].toLowerCase()}_${nomF}.png`) });
      }
      verif(`bibliothèque acier ${nomF} · profils : un U (UPN 200 : r₁, r₂, G, S), une cornière (L 100×100×10 : t, r₁, r₂, axes u-v), un tube rectangulaire (r_ext, r_int) `
        + `et un rond (Ø, t) — ${tel ? 'dans la fiche plein écran' : 'dans l\'aperçu'}, chacun avec ses axes et ses cotes, lisibles (≥ 9 px)`, !rates.length, JSON.stringify(rates));
      // ---- les cinq IPE 750 : cinq sections distinctes, chacune à SA hauteur (pas la hauteur nominale de la famille)
      await g.goto(`${BASE}/bibliotheque-acier?rubrique=profils&familles=IPE&recherche=750`);
      await attendreBib(g);
      const noms750 = await g.$$eval('#bib-tableau tbody th.nm', (xs) => xs.map((x) => x.textContent.trim()));
      const vus750 = [];
      for (const nom of noms750) {
        await choisirLigne(g, nom.replace(/×/g, 'x'));
        const a0 = await apercu(g);
        let a = a0;
        if (tel) { await ouvrirFiche(g); a = await apercu(g, 'bib_sec', '#bib-pourquoi'); await g.tap('#bib-pourquoi [data-fermer-pourquoi]'); await g.waitForTimeout(100); }
        vus750.push([nom, a.cotes.find((x) => x.startsWith('h=')), a.cotes.find((x) => x.startsWith('r=')), a0.tete, a0.doublon]);
      }
      const HAUTEURS_750 = ['h=750', 'h=753', 'h=762', 'h=770', 'h=779'];
      // (01/12/2026 : r = 20 mm, le rayon du fabricant — ArcelorMittal 2024-1, p. 48 ; la source des dimensions portait 17 ;
      //  tests/test_profiles_ipe750.py, docs/validation/profiles_ipe750_2026-12-01.md)
      verif(`bibliothèque acier ${nomF} · profils : les cinq IPE 750 (×134, ×147, ×173, ×196, ×220), cinq sections distinctes, chacune dessinée à SA hauteur `
        + `(750, 753, 762, 770, 779 mm) avec r = 20 mm (le fabricant) ; sous le nom « ${NORME_IPE} » (série courante), pas de ligne des dimensions`, noms750.length === 5
        && JSON.stringify(vus750.map((x) => x[1])) === JSON.stringify(HAUTEURS_750) && vus750.every((x) => x[2] === 'r=20' && x[3] === NORME_IPE && x[4] === false), JSON.stringify(vus750));
      await g.screenshot({ path: path.join(OUT, `site_bib_acier_ipe750_${nomF}.png`) });
      // ---- une ANCIENNE adresse (avant la refonte) rechargée : la même rubrique, la même sélection, les mêmes réglages
      const ancienne = `${BASE}/bibliotheque-acier?rubrique=profils&familles=IPE%2CHEA%2CHEB&courants=1&tri=Iy&ordre=decroissant&colonnes=h%2Cb%2Cmasse%2CIy%2CWpl_y&lignes=100&f1=Iy&min1=8000&profil=HEB+300`;
      await g.goto(ancienne);
      await attendreBib(g);
      await g.reload();
      await attendreBib(g);
      const an = await g.evaluate(() => ({ on: document.querySelector('#bib-tableau tr.on th.nm')?.textContent.trim(), nom: document.querySelector('#bib-bande .bib-val')?.firstChild?.textContent.trim(),
        pose: [...document.querySelectorAll('#bib-barre .bib-pose')].map((e) => e.textContent.replace(/\s+/g, ' ').trim()),
        cols: [...document.querySelectorAll('#bib-tableau thead th[data-sel]')].map((e) => JSON.parse(e.dataset.sel).tri), q: location.search }));
      verif(`bibliothèque acier ${nomF} · profils : une adresse d'avant la refonte, rechargée, rouvre HEB 300 (ligne allumée, aperçu), son filtre I_y ≥ 8 000 cm⁴ et son tri I_y ↓ posés, ses colonnes`,
        an.on === 'HEB 300' && an.nom === 'HEB 300' && an.pose.some((x) => /Iy ≥ 8 000 cm⁴|Iy\s*≥\s*8\s*000\s*cm⁴/.test(x)) && an.pose.some((x) => /tri : Iy ↓/.test(x))
        && JSON.stringify(an.cols) === JSON.stringify(['', 'Iy', 'h', 'b', 'masse', 'Wpl_y']), JSON.stringify(an));
      // ---- une adresse qui ouvre un profilé d'une famille NON cochée par défaut, sans « familles » (HEM 300) : sa famille
      //      se coche, sa ligne est allumée, l'aperçu le montre (retour du propriétaire, 01/12/2026)
      await g.goto(`${BASE}/bibliotheque-acier?rubrique=profils&profil=${encodeURIComponent('HEM 300')}`);
      await attendreBib(g);
      const hem = await g.evaluate(() => ({ on: document.querySelector('#bib-tableau tr.on th.nm')?.textContent.trim(), nom: document.querySelector('#bib-bande .bib-val')?.firstChild?.textContent.trim(),
        pastille: document.querySelector('.bib-puces button[title^="Poutrelles HE M ·"]')?.getAttribute('aria-pressed'), q: new URLSearchParams(location.search).get('familles') }));
      verif(`bibliothèque acier ${nomF} · profils : « ?profil=HEM 300 » sans familles (HEM non cochée par défaut) — sa famille se coche (pastille, adresse), sa ligne est allumée, l'aperçu l'ouvre`,
        hem.on === 'HEM 300' && hem.nom === 'HEM 300' && hem.pastille === 'true' && hem.q === 'IPE,HEA,HEB,HEM,UPN', JSON.stringify(hem));
      if (nomF === 'pc') {
        // une pastille retire sa famille ; « Affichage » : une colonne s'ajoute, le menu reste ouvert, un clic dehors le referme
        await g.goto(`${BASE}/bibliotheque-acier?rubrique=profils`);
        await attendreBib(g);
        await g.click('.bib-puces button[title^="Poutrelles HE A ·"]');
        await calmeBib(g);
        const f = await g.evaluate(() => ({ pastille: document.querySelector('.bib-puces button[title^="Poutrelles HE A ·"]')?.getAttribute('aria-pressed'), url: decodeURIComponent(location.search),
          hea: [...document.querySelectorAll('#bib-tableau tbody th.nm')].some((x) => /^HEA /.test(x.textContent)) }));
        verif('bibliothèque acier pc · profils : la pastille HEA retire la famille (pastille éteinte, plus aucune ligne HEA, l\'adresse suit)', f.pastille === 'false' && !f.hea && !/familles=[^&]*\bHEA\b/.test(f.url), JSON.stringify(f));
        await g.click('#bib-barre details[data-garde="affichage"] > summary');
        await g.click('#bib-barre details[data-garde="affichage"] .bib-plus-c button[title^="Wpl,z"]');
        await calmeBib(g);
        const co = await g.evaluate(() => { const d = document.querySelector('#bib-barre details[data-garde="affichage"]'), c = d.querySelector('.bib-plus-c').getBoundingClientRect();
          return { ouvert: d.open, dedans: c.left >= 0 && c.right <= innerWidth + 1 && c.bottom <= innerHeight + 1, colonne: !!document.querySelector('#bib-tableau thead th[data-sel*=\'"tri": "Wpl_z"\']') }; });
        await g.screenshot({ path: path.join(OUT, 'site_bib_acier_affichage_pc.png') });
        await g.click('#bib-bande .bib-pf-n');
        const ferme = await g.$eval('#bib-barre details[data-garde="affichage"]', (d) => !d.open);
        verif('bibliothèque acier pc · profils : le menu « Affichage » reste ouvert après un clic (data-garde), dans l\'écran ; W_pl,z s\'ajoute au tableau ; un clic dehors le referme',
          co.ouvert && co.dedans && co.colonne && ferme, JSON.stringify({ co, ferme }));
        // la colonne « Famille », masquée par défaut, se demande dans « Affichage » : elle revient après le nom, l'adresse la garde
        await g.click('#bib-barre details[data-garde="affichage"] > summary');
        await g.click('#bib-barre details[data-garde="affichage"] .bib-plus-c button[title^="La famille"]');
        await calmeBib(g);
        const cf = await g.evaluate(() => { const th = [...document.querySelectorAll('#bib-tableau thead th')].map((e) => e.className.split(' ')[0]);
          return { entetes: th.slice(0, 3), cellules: document.querySelectorAll('#bib-tableau tbody td.fa').length, lignes: document.querySelectorAll('#bib-tableau tbody tr[data-sel]').length,
            pastille: document.querySelector('#bib-barre .bib-plus-c button[title^="La famille"]')?.getAttribute('aria-pressed'), q: new URLSearchParams(location.search).get('colonnes') }; });
        await g.keyboard.press('Escape');
        verif('bibliothèque acier pc · profils : « Affichage » · « Famille » remet la colonne Famille après le nom (une cellule par ligne), sa pastille allumée, l\'adresse la garde',
          cf.entetes[0] === 'nm' && cf.entetes[1] === 'fa' && cf.cellules === cf.lignes && cf.lignes > 0 && cf.pastille === 'true' && /^famille,/.test(cf.q || ''), JSON.stringify(cf));
      }
      verif(`bibliothèque acier ${nomF} : aucune erreur JavaScript`, g.erreurs.length === 0, g.erreurs.join(' | ').slice(0, 300));
      await c.close();
    }

    // ---- NUANCES et BOULONS (révision du 01/12/2026, docs/site/BIBLIOTHEQUES.md § 2.3), aux quatre formats. Le CLIC dans
    // le tableau est l'action principale — au doigt aux tablettes et au téléphone, à la souris et au CLAVIER au PC — :
    // une case f_y choisit la nuance ET la tranche, une case de la matrice le boulon ET la classe ; la ligne, la colonne et
    // la case s'allument, l'adresse garde les deux. Puis la fiche du boulon (ses deux vues, lisibles À L'ÉCRAN), la recette
    // « Vérifier un boulon » saisie dans les champs, « Agrandir la fiche », la bascule « Précontraints » et sa recette, et
    // les ANCIENNES adresses (« S355 (fu 490) » ; boulon, classe et vue=classes).
    const etatAcier = (pg) => pg.evaluate(() => {
      const vis = (e) => !!e && e.checkVisibility({ visibilityProperty: true, opacityProperty: true });
      const net = (s) => (s || '').replace(/\s+/g, ' ').trim();
      const cadre = document.getElementById('bib-tableau').getBoundingClientRect();
      const cur = document.querySelector('#bib-tableau td.cur');
      const rc = cur && cur.getBoundingClientRect();
      const svgs = [...document.querySelectorAll('#bib-tableau svg.bbl-svg')].filter(vis).map((s) => {
        const k = s.getBoundingClientRect().width / s.viewBox.baseVal.width;
        return { id: s.id, w: Math.round(s.getBoundingClientRect().width),
          police: +Math.min(...[...s.querySelectorAll('text:not([aria-hidden="true"])')].map((t) => parseFloat(getComputedStyle(t).fontSize) * k)).toFixed(1) };
      });
      return { q: Object.fromEntries(new URLSearchParams(location.search)), v: (document.querySelector('.bib-val') || {}).textContent?.replace(/\s/g, ''),
        cur: cur ? cur.textContent.replace(/\s/g, '') : null, curVu: !!rc && vis(cur) && rc.top >= cadre.top - 1 && rc.bottom <= cadre.bottom + 1 && rc.top >= 0 && rc.bottom <= innerHeight,
        thOn: [...document.querySelectorAll('#bib-tableau table[data-axes] thead th.on')].filter(vis).map((t) => net(t.textContent)),
        ligne: net(document.querySelector('#bib-tableau table[data-axes] tbody tr.on th.nm')?.textContent), svgs,
        marquage: [...document.querySelectorAll('#bib-tableau svg#bbl_tete text[data-marquage]')].filter(vis).map((t) => t.textContent),
        fiche: net(document.querySelector('#bib-tableau .bbl-fh b')?.textContent), verdict: net(document.querySelector('#bib-tableau .bbl-vd')?.textContent),
        ctl: Object.fromEntries([...document.querySelectorAll('#bib-tableau tr[data-controle]')].map((t) => [t.dataset.controle, net(t.querySelector('.eta').textContent)])),
        classes: [...document.querySelectorAll('#bib-tableau .bbl-mat thead th.k b')].map((x) => x.textContent),
        outil: net(document.querySelector('#bib-tableau .bbl-outil')?.textContent), intro: net(document.querySelector('#bib-tableau .bbl-intro')?.textContent),
        bande: net(document.getElementById('bib-bande').textContent), deborde: document.documentElement.scrollWidth > innerWidth };
    });
    // un geste sur un élément du cadre : amené au milieu de l'écran (la barre du bas du téléphone ne le cache pas), puis
    // touché au doigt ou cliqué ; la réponse du moteur attendue
    const choisir = async (pg, sel, doigt) => {
      const el = await pg.$(sel);
      await el.evaluate((e) => e.scrollIntoView({ block: 'center', inline: 'nearest' }));
      if (doigt) await el.tap(); else await el.click();
      await calmeBib(pg);
    };
    const saisir = async (pg, param, valeur) => {
      const sel = `#bib-tableau input[data-param="${param}"]`;
      await pg.$eval(sel, (e) => e.scrollIntoView({ block: 'center' }));
      await pg.fill(sel, valeur);
      await pg.press(sel, 'Enter');
      await calmeBib(pg);
    };
    // chaque TEXTE des dessins de boulon tient dans son SVG : sa boîte (getBBox, ramenée au repère du SVG par les
    // matrices — un texte couché compris) contre la viewBox, à 2 px au moins du bord À L'ÉCRAN. (01/12/2026 : « m = 14,8 »
    // était coupé au bord droit du M16 par défaut — la viewBox ignorait le texte que la cote rejetait hors de ses traits —,
    // et « L = 80 » mordait le haut ; un SVG coupe ce qui dépasse.)
    const textesHorsDessin = (pg, ou) => pg.evaluate((ou) => {
      const hors = [];
      let n = 0;
      for (const svg of document.querySelectorAll(`${ou} svg.bbl-svg`)) {
        if (!svg.checkVisibility()) continue;
        const vb = svg.viewBox.baseVal, inv = svg.getScreenCTM().inverse(), k = svg.getBoundingClientRect().width / vb.width;
        for (const t of svg.querySelectorAll('text')) {
          n += 1;
          const bb = t.getBBox(), m = inv.multiply(t.getScreenCTM());
          const pts = [[bb.x, bb.y], [bb.x + bb.width, bb.y], [bb.x, bb.y + bb.height], [bb.x + bb.width, bb.y + bb.height]]
            .map(([x, y]) => new DOMPoint(x, y).matrixTransform(m));
          const xs = pts.map((p) => p.x), ys = pts.map((p) => p.y);
          const marge = Math.min(Math.min(...xs) - vb.x, vb.x + vb.width - Math.max(...xs), Math.min(...ys) - vb.y, vb.y + vb.height - Math.max(...ys)) * k;
          if (!(marge >= 2)) hors.push(`${svg.id} « ${t.textContent} » ${marge.toFixed(1)} px`);
        }
      }
      return { n, hors };
    }, ou);
    // les dessins difficiles : l'écrou plus étroit que son texte (M16 : « m = 14,8 »), une longueur rompue, une vis
    // entièrement filetée, des cotes non renseignées, une longueur trop courte pour le serrage, l'ensemble précontraint
    const CAS_DESSINS = ['boulon=M16&classe=8.8', 'boulon=M12&longueur=200&plan=tige', 'boulon=M36&vis=4017', 'boulon=M22&longueur=60',
      'boulon=M36&longueur=30', 'boulon=M27&longueur=500', 'mode=precontraints&boulon=M20', 'mode=precontraints&boulon=M36&longueur=40&systeme=hv'];
    const RECETTE_BOULON = [['40', '60', { cisaillement: '0,425', traction: '0,425', interaction: '0,729' }, 'Boulon conforme'],
      ['47,04', '98,784', { cisaillement: '0,500', traction: '0,700', interaction: '1,000' }, 'Boulon conforme'],
      ['75', '50', { cisaillement: '0,797', traction: '0,354', interaction: '1,050' }, 'Boulon non conforme'],
      ['0', '150', { cisaillement: '0,000', traction: '1,063', interaction: '0,759' }, 'Boulon non conforme']];
    for (const [nomF, w, h, tel] of FORMATS_BIB) {
      const doigt = nomF !== 'pc';                         // tablettes et téléphone : au doigt
      const c = await b.newContext({ viewport: { width: w, height: h }, deviceScaleFactor: 2, isMobile: tel, hasTouch: doigt });
      const g = await c.newPage();
      g.erreurs = [];
      g.on('pageerror', (e) => g.erreurs.push(e.message));
      g.on('console', (m) => { if (m.type() === 'error') g.erreurs.push(m.text().slice(0, 300)); });
      const geste = doigt ? 'un doigt' : 'un clic';
      // ---------------- Nuances
      await g.goto(`${BASE}/bibliotheque-acier?rubrique=nuances`);
      await attendreBib(g);
      const sansCommande = await g.evaluate(() => !document.querySelector('#bib-barre [data-param], #bib-barre select, #bib-barre .seg'));
      await choisir(g, '#bib-tableau td[data-sel=\'{"nuance": "S355", "epaisseur": "40"}\']', doigt);
      const n1 = await etatAcier(g);
      verif(`nuances ${nomF} : plus de menu « Nuance » ni de boutons d'épaisseur ; ${geste} sur la case S355 × 16–40 choisit la nuance ET la tranche — la ligne S355, la colonne 16–40, la case et la bande de f_u 3–100 allumées, f_y = 345 MPa, l'adresse garde les deux`,
        sansCommande && n1.q.nuance === 'S355' && n1.q.epaisseur === '40' && n1.v === '345MPa' && n1.cur === '345' && n1.curVu && /^S355\s?S355JR$/.test(n1.ligne)
        && n1.thOn.includes('16–40') && n1.thOn.includes('3–100') && !n1.deborde, JSON.stringify(n1));
      verif(`nuances ${nomF} : la bande dit la tranche qui a servi à f_y (16 < t ≤ 40 mm) et celle, propre, de f_u (3 ≤ t ≤ 100 mm)`,
        /tranche 16 < t ≤ 40 mm/.test(n1.bande) && /fu = 470\sMPa, tranche 3 ≤ t ≤ 100 mm/.test(n1.bande), n1.bande);
      await g.screenshot({ path: path.join(OUT, `site_bib_acier_nuances_clic_${nomF}.png`), fullPage: tel });
      if (!doigt) {
        await g.focus('#bib-tableau td.cur');
        await g.keyboard.press('ArrowRight');
        await g.keyboard.press('Enter');
        await calmeBib(g);
        const n2 = await etatAcier(g);
        const focus = await g.evaluate(() => document.activeElement?.classList.contains('cur'));
        verif('nuances pc : au CLAVIER (le tableau est un arrêt de tabulation) → puis Entrée passe à la tranche 40–63 : 335 MPa, la case allumée garde le focus',
          n2.q.epaisseur === '63' && n2.v === '335MPa' && n2.thOn.includes('40–63') && focus, JSON.stringify({ n2, focus }));
      }
      await g.goto(`${BASE}/bibliotheque-acier?rubrique=nuances&nuance=${encodeURIComponent('S355 (fu 490)')}&epaisseur=40`);
      await attendreBib(g);
      const n3 = await etatAcier(g);
      const n3b = await g.evaluate(() => ({ av: (document.querySelector('#bib-bande .bib-av') || {}).textContent || '',
        noms: [...document.querySelectorAll('#bib-tableau tbody th.nm')].map((x) => x.firstChild.textContent.trim()) }));
      verif(`nuances ${nomF} : une ANCIENNE adresse « S355 (fu 490) » se relit — plus de ligne à ce nom, la ligne S355 et sa case 16–40 allumées, l'adresse inchangée, la bande dit f_u = 470 MPa`,
        n3.q.nuance === 'S355 (fu 490)' && !n3b.noms.includes('S355 (fu 490)') && /^S355\s?S355JR$/.test(n3.ligne) && n3.cur === '345' && /fu = 470/.test(n3b.av)
        && /anciennes notes/.test(n3b.av), JSON.stringify({ n3, n3b }));
      // ---------------- Boulons
      await g.goto(`${BASE}/bibliotheque-acier?rubrique=boulons`);
      await attendreBib(g);
      const textes = { defaut: await textesHorsDessin(g, '#bib-tableau') };     // M16 8.8, la page telle qu'elle s'ouvre
      await choisir(g, '#bib-tableau td[data-sel=\'{"boulon": "M20", "classe": "10.9"}\']', doigt);
      const b1 = await etatAcier(g);
      verif(`boulons ${nomF} : ${geste} sur la case M20 × 10.9 de la matrice choisit le boulon ET la classe — la ligne M20, la colonne 10.9 et la case allumées, la fiche « M20 · classe 10.9 », F_v,Rd = 98,00 kN, l'adresse garde les deux`,
        b1.q.boulon === 'M20' && b1.q.classe === '10.9' && b1.curVu && /^M20/.test(b1.ligne) && b1.thOn.some((t) => t.startsWith('10.9')) && b1.fiche === 'M20 · classe 10.9'
        && b1.v === '98,00kN' && !b1.deborde, JSON.stringify(b1));
      // (01/12/2026, retour du bureau : « agrandis les cotes » — le seuil passe de 9,5 à 12 px)
      verif(`boulons ${nomF} : la fiche montre la vue de côté cotée et la vue de tête hexagonale, lisibles À L'ÉCRAN (largeur > 150 px, textes ≥ 12 px)`,
        b1.svgs.length === 2 && b1.svgs.every((s) => s.w > 150 && s.police >= 12), JSON.stringify(b1.svgs));
      verif(`boulons ${nomF} : la tête porte le MARQUAGE de la case choisie — « M20 » et « 10.9 », comme sur une vraie tête de vis`,
        JSON.stringify(b1.marquage) === '["M20","10.9"]', JSON.stringify(b1.marquage));
      await choisir(g, '#bib-tableau td[data-sel=\'{"boulon": "M20", "classe": "8.8"}\']', doigt);
      const ecarts = [];
      for (const [fv, ft, attendu, vd] of RECETTE_BOULON) {
        await saisir(g, 'Fv', fv);
        await saisir(g, 'Ft', ft);
        const e = await etatAcier(g);
        if (JSON.stringify(e.ctl) !== JSON.stringify(attendu) || !e.verdict.startsWith(vd) || e.q.Fv === undefined) ecarts.push({ fv, ft, ctl: e.ctl, verdict: e.verdict });
      }
      verif(`boulons ${nomF} : « Vérifier un boulon », M20 8.8, saisi dans les champs — 40/60 → 0,729 ; 47,04/98,784 → 1,000 conforme ; 75/50 → 1,050 non conforme ; 0/150 → traction 1,063 non conforme`,
        !ecarts.length, JSON.stringify(ecarts));
      await saisir(g, 'Fv', '');
      const att = await etatAcier(g);
      verif(`boulons ${nomF} : F_v,Ed vidé → le verdict EN ATTENTE (aucun « conforme »)`, att.verdict.startsWith('En attente') && !/onforme/.test(att.verdict), att.verdict);
      await g.screenshot({ path: path.join(OUT, `site_bib_acier_boulons_fiche_${nomF}.png`), fullPage: tel });
      if (!doigt) {
        await g.focus('#bib-tableau td.cur');
        await g.keyboard.press('ArrowDown');
        await g.keyboard.press('Enter');
        await calmeBib(g);
        const k1 = await etatAcier(g);
        verif('boulons pc : au CLAVIER ↓ puis Entrée passe au M22 dans la même classe (8.8) — ligne et colonne suivent', k1.q.boulon === 'M22' && k1.q.classe === '8.8' && /^M22/.test(k1.ligne)
          && k1.thOn.some((t) => t.startsWith('8.8')), JSON.stringify(k1));
      }
      await choisir(g, '#bib-tableau [data-pourquoi]', doigt);
      await g.waitForTimeout(150);
      const ag = await g.evaluate(() => { const p = document.getElementById('bib-pourquoi'), vis = (e) => !!e && e.checkVisibility(), q = new URLSearchParams(location.search);
        return { ouvert: !p.hidden && vis(p), cote: vis(p.querySelector('svg#bbl_cote_g')), tete: vis(p.querySelector('svg#bbl_tete_g')),
          cotes: p.querySelectorAll('.bbl-cotes tr').length, nr: (p.querySelector('.bbl-cotes')?.textContent.match(/non renseignée/g) || []).length,
          marque: [...p.querySelectorAll('svg#bbl_tete_g text[data-marquage]')].map((t) => t.textContent), choix: [q.get('boulon'), q.get('classe')] }; });
      verif(`boulons ${nomF} : « Agrandir la fiche » ouvre le détail — les deux vues en grand, TOUTES les cotes (11), les non renseignées dites ; la tête agrandie porte le marquage de la case choisie`,
        ag.ouvert && ag.cote && ag.tete && ag.cotes === 11 && ag.nr >= 2 && JSON.stringify(ag.marque) === JSON.stringify(ag.choix), JSON.stringify(ag));
      textes.agrandir = await textesHorsDessin(g, '#bib-pourquoi');
      await g.screenshot({ path: path.join(OUT, `site_bib_acier_boulons_agrandir_${nomF}.png`) });
      if (doigt) await g.tap('#bib-pourquoi [data-fermer-pourquoi]'); else await g.keyboard.press('Escape');
      await g.waitForTimeout(100);
      verif(`boulons ${nomF} : la fiche agrandie se referme, la sélection reste`, await g.$eval('#bib-pourquoi', (p) => p.hidden) && new URL(g.url()).searchParams.get('boulon') === (doigt ? 'M20' : 'M22'));
      // ---------------- Précontraints
      await choisir(g, '.bib-barre .seg[data-param="mode"] button[data-valeur="precontraints"]', doigt);
      const p1 = await etatAcier(g);
      verif(`boulons ${nomF} : « Précontraints » — la matrice n'a que 8.8 et 10.9, le texte imposé est affiché, μ non saisi → « À compléter »`,
        p1.q.mode === 'precontraints' && JSON.stringify(p1.classes) === '["8.8","10.9"]' && p1.intro.startsWith('Un boulon précontraint est serré de façon contrôlée pour comprimer les pièces.')
        && /À compléter/.test(p1.verdict), JSON.stringify({ classes: p1.classes, intro: p1.intro.slice(0, 60), verdict: p1.verdict }));
      if (p1.q.boulon !== 'M20') await choisir(g, '#bib-tableau td[data-sel=\'{"boulon": "M20", "classe": "8.8"}\']', doigt);
      await saisir(g, 'mu', '0,30');
      await saisir(g, 'Fvg', '30');
      await saisir(g, 'Ftg', '20');
      const p2 = await etatAcier(g);
      verif(`boulons ${nomF} : précontraint M20 8.8, μ = 0,30, catégorie B — F_p,C = 137,20 kN, 37,42 kN sans traction, 33,05 kN avec 20 kN, glissement vérifié ; la bande dit 33,05`,
        /137,20 kN/.test(p2.outil) && /37,42 kN/.test(p2.outil) && /33,05 kN/.test(p2.outil) && /Glissement vérifié/.test(p2.verdict) && p2.v === '33,05kN', JSON.stringify({ outil: p2.outil.slice(0, 400), v: p2.v }));
      verif(`boulons ${nomF} : précontraint, la tête porte la marque du système avec la classe — « M20 » et « HR 8.8 »`,
        JSON.stringify(p2.marquage) === '["M20","HR 8.8"]', JSON.stringify(p2.marquage));
      await choisir(g, '#bib-tableau .seg[data-param="categorie"] button[data-valeur="C"]', doigt);
      const p3 = await etatAcier(g);
      verif(`boulons ${nomF} : catégorie C — γ_M3 = 1,25, 29,09 kN avec 20 kN, glissement NON vérifié (30 / 29,09 = 1,031)`,
        /29,09 kN/.test(p3.outil) && /1,031/.test(p3.outil) && /Glissement non vérifié/.test(p3.verdict), JSON.stringify({ outil: p3.outil.slice(0, 300), verdict: p3.verdict }));
      textes.precontraint = await textesHorsDessin(g, '#bib-tableau');
      verif(`boulons ${nomF} : chaque TEXTE de cote des dessins tient dans son SVG, à 2 px au moins du bord (getBBox contre la viewBox) — M16 8.8 à l'ouverture, « Agrandir la fiche », précontraint`,
        Object.values(textes).every((x) => x.n >= 8 && !x.hors.length), JSON.stringify(textes));
      await g.screenshot({ path: path.join(OUT, `site_bib_acier_boulons_precontraints_${nomF}.png`), fullPage: tel });
      // les dessins difficiles, au PC et au téléphone : la fiche et « Agrandir la fiche »
      if (nomF === 'pc' || tel) {
        const durs = [];
        let n = 0;
        for (const q of CAS_DESSINS) {
          await g.goto(`${BASE}/bibliotheque-acier?rubrique=boulons&${q}`);
          await attendreBib(g);
          const a = await textesHorsDessin(g, '#bib-tableau');
          await choisir(g, '#bib-tableau [data-pourquoi]', doigt);
          await g.waitForTimeout(150);
          const z = await textesHorsDessin(g, '#bib-pourquoi');
          n += a.n + z.n;
          if (a.hors.length || z.hors.length || a.n < 8 || z.n < 8) durs.push({ q, fiche: a, agrandir: z });
        }
        verif(`boulons ${nomF} : les dessins DIFFICILES (${CAS_DESSINS.length} cas : écrou plus étroit que son texte, longueur rompue ou trop courte, ISO 4017, n.r., précontraint) gardent chaque texte dans leur SVG, fiche et « Agrandir »`,
          !durs.length && n > 16 * CAS_DESSINS.length, JSON.stringify({ n, durs }).slice(0, 900));
      }
      // ---------------- une ANCIENNE adresse des boulons, puis rechargée
      await g.goto(`${BASE}/bibliotheque-acier?rubrique=boulons&boulon=M20&classe=10.9&vue=classes`);
      await attendreBib(g);
      const v1 = await etatAcier(g);
      await g.reload();
      await attendreBib(g);
      const v2 = await etatAcier(g);
      verif(`boulons ${nomF} : une ANCIENNE adresse (boulon=M20&classe=10.9&vue=classes) rouvre le tableau des classes, 10.9 allumée (f_ub 1 000), la fiche du M20 10.9 ; rechargée, la même`,
        v1.cur === '1000' && v1.fiche === 'M20 · classe 10.9' && v1.q.vue === 'classes' && v2.cur === v1.cur && v2.fiche === v1.fiche && v2.v === v1.v, JSON.stringify({ v1, v2 }));
      verif(`nuances et boulons ${nomF} : aucune erreur JavaScript`, g.erreurs.length === 0, g.erreurs.join(' | ').slice(0, 300));
      await c.close();
    }

    // ---- RÉSISTANCE DES BARRES (rubrique « barres » : api_web/biblio_barres.py, docs/site/BIBLIOTHEQUES.md § 2.3 —
    // refonte du 02/12/2026), aux quatre formats. Le CLIC dans le tableau reste l'action principale — au doigt aux
    // tablettes et au téléphone, à la souris et au CLAVIER au PC. La FICHE, dans l'ordre demandé : la désignation, un ou deux
    // résultats avec leur libellé complet (en gros), l'hypothèse dessous, UN croquis compact et UNE commande « Agrandir »,
    // l'outil, « Comparer les valeurs » et « Références et hypothèses » REPLIÉS ; ni bande ni sources au bas de la page.
    // Après une nouvelle sélection, la fiche est montrée par son HAUT (à côté du tableau : elle défile seule et revient en
    // haut ; dessous : la page ou le cadre descend jusqu'à elle) ; une saisie dans l'outil ne la fait pas remonter. Les
    // trois familles : « Tige filetée » (la recette « Vérifier mes efforts » saisie dans les champs — courant 0,853, limite
    // 1,000, dépassement 1,050 —, un champ incomplet, un CHANGEMENT DE BARRE après la saisie : le verdict suit la nouvelle),
    // « Tige de coffrage » (la charge admissible du fabricant, aucun cisaillement, l'accessoire qui gouverne la 26 FA 0105,
    // le lien de la brochure dans le volet), « Fer à béton HA » (section et traction ELU, « Sous réserve d'un ancrage
    // suffisant », « Vérifier l'ancrage » au même Ø, « Comparer » : ELU et Bureau). La recherche (une recherche sans
    // résultat EFFACE la fiche). Les dessins, CE QUE L'ŒIL VOIT : chaque texte dans son SVG (getBBox), les pointes des
    // efforts posées et visibles. Une adresse rechargée.
    const etatBarres = (pg) => pg.evaluate(() => {
      const vis = (e) => !!e && e.checkVisibility({ visibilityProperty: true, opacityProperty: true });
      const net = (s) => (s || '').replace(/\s+/g, ' ').trim();
      const R = (e) => e.getBoundingClientRect();
      const cadre = document.getElementById('bib-tableau'), rcad = R(cadre);
      const f = document.querySelector('#bib-tableau .brs-f'), t = document.querySelector('#bib-tableau .bbl-t');
      const rf = f && R(f), rt = t && R(t);
      const dessins = f ? [...f.querySelectorAll('svg.bbl-svg')].filter(vis).map((s) => {
        const k = R(s).width / s.viewBox.baseVal.width, ts = [...s.querySelectorAll('text')].filter(vis);
        return { id: s.id, w: Math.round(R(s).width), police: ts.length ? +Math.min(...ts.map((x) => parseFloat(getComputedStyle(x).fontSize) * k)).toFixed(1) : 0,
          textes: ts.map((x) => net(x.textContent)),
          pointes: [...s.querySelectorAll('path[data-effort]')].filter(vis).map((p) => [p.dataset.effort, Math.round(Math.max(R(p).width, R(p).height))]) };
      }) : [];
      const vals = f ? [...f.querySelectorAll('.brs-val')].filter(vis).map((v) => ({ lib: net(v.querySelector('dt > span')?.textContent),
        v: net(v.querySelector('dd > b')?.textContent), px: Math.round(parseFloat(getComputedStyle(v.querySelector('dd > b')).fontSize)) })) : [];
      // les deux volets : ouverts ou non (ce que l'œil voit : le contenu caché ne se voit pas, le bouton se voit)
      const replis = f ? Object.fromEntries([...f.querySelectorAll('.fo-repli[data-repli]')].map((s) => [s.dataset.repli,
        { ouvert: vis(s.querySelector('.fo-repli-c')), bouton: vis(s.querySelector('.fo-repli-b')) }])) : {};
      const haut = (sel) => { const e = f?.querySelector(sel); return e && vis(e) ? R(e) : null; };
      const pos = { nom: haut('.brs-nom'), vals: haut('.brs-vals'), cond: haut('.brs-cond'), croquis: haut('.brs-croquis'), outil: haut('.bbl-outil'),
        comparer: haut('[data-repli="brs-comparer"]'), references: haut('[data-repli="brs-references"]') };
      const bas = (r) => (r ? r.bottom : -1e9);
      // l'ordre de la fiche : la désignation, les résultats, l'hypothèse ; le croquis à côté des résultats (fiche large) ou
      // dessous ; l'outil, puis « Comparer », puis « Références et hypothèses » EN BAS
      const ordre = !!(pos.nom && pos.vals && pos.cond && pos.croquis && pos.references) && pos.nom.bottom <= pos.vals.top + 1 && pos.vals.bottom <= pos.cond.top + 1
        && pos.croquis.top >= pos.vals.top - 1 && (!pos.outil || pos.outil.top >= Math.max(pos.cond.bottom, pos.croquis.bottom) - 1)
        && (!pos.comparer || pos.comparer.top >= Math.max(bas(pos.outil), pos.cond.bottom, pos.croquis.bottom) - 1)
        && pos.references.top >= Math.max(bas(pos.comparer), bas(pos.outil), pos.croquis.bottom) - 1;
      // le texte d'exemple de la recherche tient-il ENTIER dans son champ ? (mesuré au canevas, dans la police du champ)
      const champ = document.querySelector('#bib-barre input[data-param="recherche"]');
      let exemple = null;
      if (champ) {
        const cs = getComputedStyle(champ), ctx = document.createElement('canvas').getContext('2d');
        ctx.font = `${cs.fontStyle} ${cs.fontWeight} ${cs.fontSize} ${cs.fontFamily}`;
        const large = ctx.measureText(champ.placeholder).width, dispo = champ.clientWidth - parseFloat(cs.paddingLeft) - parseFloat(cs.paddingRight);
        exemple = { texte: champ.placeholder, large: Math.round(large), dispo: Math.round(dispo), tient: large <= dispo + 0.5 };
      }
      // la case allumée de la matrice (une tige), sinon la ligne allumée de la liste (coffrage, fer)
      const cur = document.querySelector('#bib-tableau td.cur') || document.querySelector('#bib-tableau tr.on'), rc = cur && R(cur);
      const rcz = t ? R(t) : rcad;
      // la rubrique ouverte, ENTIÈRE dans le menu (au téléphone, le menu défile en largeur)
      const menu = document.querySelector('.bib-menu'), mOn = menu?.querySelector('.bib-m.on');
      const menuOn = !!mOn && vis(mOn) && R(mOn).left >= R(menu).left - 1 && R(mOn).right <= R(menu).right + 1 && R(mOn).right <= innerWidth + 1;
      // la zone où la fiche se lit : à côté du tableau, la fiche elle-même (elle défile seule) ; dessous, le cadre s'il
      // défile, sinon l'écran sous l'en-tête collant du téléphone
      const seule = !!f && getComputedStyle(f).overflowY !== 'visible';
      const cadreDefile = getComputedStyle(cadre).overflowY !== 'visible' && cadre.scrollHeight > cadre.clientHeight + 1;
      const mh = document.querySelector('.mhead'), entete = mh && vis(mh) ? R(mh).bottom : 0;
      const zone = seule ? rcad : (cadreDefile ? rcad : { top: entete, bottom: innerHeight, height: innerHeight - entete });
      const lien = document.querySelector('#bib-tableau .brs-f a.brs-ancrage');
      return { q: Object.fromEntries(new URLSearchParams(location.search)), titre: net(document.getElementById('bib-titre')?.textContent), menuOn, exemple,
        famille: document.querySelector('#bib-barre .seg[data-param="famille"] button.on')?.dataset.valeur || null,
        fiche: net(f?.querySelector('.brs-nom')?.textContent), ref: net(f?.querySelector('.brs-ref')?.textContent), vals, dessins, replis, ordre,
        cond: f ? [...f.querySelectorAll('.brs-cond li')].filter(vis).map((x) => net(x.textContent)) : [],
        avert: f ? [...f.querySelectorAll(':scope > .bib-av')].filter(vis).map((a) => net(a.textContent)) : [],
        agrandir: [...document.querySelectorAll('#bib-tableau [data-pourquoi], #bib-bande [data-pourquoi], #bib-barre [data-pourquoi]')].filter(vis).length,
        bandeVue: vis(document.getElementById('bib-bande')) && !!net(document.getElementById('bib-bande')?.textContent),
        sourcesVues: !!net(document.getElementById('bib-sources')?.textContent),
        verdict: net(f?.querySelector('.bbl-vd')?.textContent),
        ctl: f ? Object.fromEntries([...f.querySelectorAll('tr[data-controle]')].map((x) => [x.dataset.controle, net(x.querySelector('.eta').textContent)])) : {},
        cmp: f ? [...f.querySelectorAll('.brs-cmp tbody tr')].map((x) => [net(x.querySelector('th')?.firstChild?.textContent), ...[...x.querySelectorAll('td b')].map((b) => net(b.textContent)),
          net(x.querySelector('th small')?.textContent)]) : [],
        docs: f ? [...f.querySelectorAll('a.brs-lien-doc')].map((a) => ({ href: a.getAttribute('href'), cible: a.getAttribute('target'), vu: vis(a) })) : [],
        lien: lien && vis(lien) ? { href: lien.getAttribute('href'), texte: net(lien.textContent) } : null,
        champs: [...document.querySelectorAll('#bib-tableau [data-param]')].map((x) => x.dataset.param),
        vide: net(document.querySelector('#bib-tableau .brs-vide b')?.textContent), offres: [...document.querySelectorAll('#bib-tableau .brs-vide button')].filter(vis).map((x) => net(x.textContent)),
        ficheVide: !!f && f.classList.contains('brs-f-vide') && vis(f) ? net(f.textContent) : null,
        aCote: !!(rf && rt) && rf.left >= rt.right - 1 && rf.top < rt.bottom, dessous: !!(rf && rt) && rf.top >= rt.bottom - 1, ficheLarge: rf ? Math.round(rf.width) : 0,
        seule, ficheDefile: f ? Math.round(f.scrollTop) : null, ficheHaut: rf ? Math.round(rf.top) : null, zone: { haut: Math.round(zone.top), h: Math.round(zone.height) },
        // la fiche montrée par son HAUT : à côté, sa zone est en haut et son haut dans le cadre ; dessous, son haut se voit
        // et il est dans le premier tiers de ce qui défile — ou la fiche ENTIÈRE se voit, ou ce qui défile est au bout de sa
        // course (une fiche courte sous une liste courte : en portrait, la tige de coffrage se lit entière sous le tableau)
        enHaut: !!rf && (seule ? f.scrollTop === 0 && rf.top >= rcad.top - 1 && rf.top <= rcad.top + 40
          : rf.top >= zone.top - 1 && (rf.top <= zone.top + zone.height / 3 || rf.bottom <= zone.top + zone.height + 1
            || (cadreDefile ? cadre.scrollTop >= cadre.scrollHeight - cadre.clientHeight - 1 : scrollY >= document.documentElement.scrollHeight - innerHeight - 1))),
        // ce que le tableau dépasse de sa colonne en LARGEUR (0 ou moins : il y tient)
        tableDepasse: t ? Math.round((t.scrollWidth - t.clientWidth) * 10) / 10 : null,
        lignes: [...document.querySelectorAll('#bib-tableau table.bib-tab tbody tr:not(.brs-grp)')].filter(vis).map((x) => net(x.querySelector('th')?.textContent)),
        on: net(document.querySelector('#bib-tableau table.bib-tab tbody tr.on th')?.textContent),
        cur: cur ? cur.textContent.replace(/\s/g, '') : null,
        curVu: !!rc && vis(cur) && rc.top >= Math.max(rcz.top, 0) - 1 && rc.bottom <= Math.min(rcz.bottom, innerHeight) + 1,
        deborde: document.documentElement.scrollWidth > innerWidth };
    });
    // [tige, F_v,Ed, F_t,Ed, η attendus (tableau 3.4 : F_v / F_v,Rd, F_t / F_t,Rd, F_v / F_v,Rd + F_t / (1,4 · F_t,Rd)), verdict]
    // — M16 8.8 : F_t,Rd = 0,9 · 800 · 157 / 1,25 = 90,432 kN, F_v,Rd = 0,6 · 800 · 157 / 1,25 = 60,288 kN ; M20 8.8 : 141,12 et 94,08 kN
    const RECETTE_TIGE = [['M16', '30', '45', { cisaillement: '0,498', traction: '0,498', interaction: '0,853' }, 'M16 8.8 conforme'],
      ['M20', '47,04', '98,784', { cisaillement: '0,500', traction: '0,700', interaction: '1,000' }, 'M20 8.8 conforme'],
      ['M20', '75', '50', { cisaillement: '0,797', traction: '0,354', interaction: '1,050' }, 'M20 8.8 non conforme']];
    // M12 8.8 (A_s = 84,3 mm²) sous les mêmes 30 / 45 kN que la M16, écrit ICI : F_v,Rd = 0,6 · 800 · 84,3 / 1,25 = 32,371 kN,
    // F_t,Rd = 48,557 kN → 0,927 · 0,927 · 0,927 + 45 / (1,4 × 48,557) = 1,589
    const M12_3045 = { cisaillement: '0,927', traction: '0,927', interaction: '1,589' };
    const PLACE_FICHE = { pc: 'aCote', tablette: 'aCote', portrait: 'dessous', tel: 'dessous' };
    for (const [nomF, w, h, tel] of FORMATS_BIB) {
      const doigt = nomF !== 'pc';                         // tablettes et téléphone : au doigt
      const c = await b.newContext({ viewport: { width: w, height: h }, deviceScaleFactor: 2, isMobile: tel, hasTouch: doigt });
      const g = await c.newPage();
      g.erreurs = [];
      g.on('pageerror', (e) => g.erreurs.push(e.message));
      g.on('console', (m) => { if (m.type() === 'error') g.erreurs.push(m.text().slice(0, 300)); });
      const geste = doigt ? 'un doigt' : 'un clic';
      const place = PLACE_FICHE[nomF] === 'aCote' ? 'À CÔTÉ du tableau' : 'SOUS le tableau';
      const textes = {};
      // les PHOTOS (pour l'œil) : l'écran ; au téléphone, la page entière ; et la fiche entière au téléphone, les barres
      // fixes du haut et du bas masquées pendant la photo (elles se posaient au milieu de l'image recousue)
      const photoEcran = async (nom) => { await g.screenshot({ path: path.join(OUT, nom), fullPage: tel }); };
      const photoFiche = (nom) => g.locator('#bib-tableau .brs-f').screenshot({ path: path.join(OUT, nom), style: 'header.mhead, nav.mnav { visibility: hidden !important; }' });
      // la fiche lisible à l'écran : à sa place, dans l'ordre, les deux volets FERMÉS, UN croquis assez large (ses textes
      // de 11 px au moins), les résultats en gros (20 px au moins), une seule commande d'agrandissement, ni bande ni
      // sources ; au téléphone, pleine largeur ; le tableau tient dans sa colonne
      const lisible = (e, nVolets) => e[PLACE_FICHE[nomF]] && e.ordre && Object.keys(e.replis).length === nVolets && Object.values(e.replis).every((x) => !x.ouvert && x.bouton)
        && e.dessins.length === 1 && e.dessins.every((d) => d.w >= 150 && d.police >= 11) && e.vals.length >= 1 && e.vals.every((k) => k.px >= 20)
        && e.agrandir === 1 && !e.bandeVue && !e.sourcesVues && e.tableDepasse <= 0 && !e.deborde && (!tel || e.ficheLarge >= w - 40);
      // ---------------- Tige filetée (la famille à l'ouverture)
      await g.goto(`${BASE}/bibliotheque-acier?rubrique=barres`);
      await attendreBib(g);
      const t0 = await etatBarres(g);
      textes.tige = await textesHorsDessin(g, '#bib-tableau');
      verif(`barres ${nomF} : « Barres » s'ouvre sur « Résistance des barres » · « Tige filetée » (la rubrique ENTIÈRE dans le menu) — M16 × 8.8 allumée (90,43 / 60,29), sa fiche ${place} : `
        + 'la désignation, « Traction ELU » 90,43 et « Cisaillement ELU par plan » 60,29 en gros, l\'hypothèse (A_s au plan cisaillé, sans bras de levier), un croquis, l\'outil, '
        + 'les deux volets repliés, une seule commande « Agrandir », ni bande ni sources',
        t0.titre === 'Résistance des barres' && t0.menuOn && t0.famille === 'tige' && t0.cur === '90,4360,29' && t0.curVu && t0.fiche === 'Tige filetée M16 · classe 8.8'
        && t0.ref === 'Tige entièrement filetée M16 × 2 (pas gros ISO) · classe 8.8 (EN ISO 898-1) · filet roulé'
        && JSON.stringify(t0.vals.map((k) => [k.lib, k.v])) === JSON.stringify([['Traction ELU', '90,43'], ['Cisaillement ELU par plan', '60,29']])
        && t0.cond.some((x) => /^Plan de cisaillement dans le filetage : As = 157 mm²/.test(x)) && t0.cond.some((x) => /^Sans bras de levier/.test(x))
        && lisible(t0, 2), JSON.stringify(t0));
      const exempleAttendu = tel ? 'M20 · 20 FA · Ø16' : 'M20 · 8.8 · 20 FA · BE 500 · Ø16';
      verif(`barres ${nomF} : le texte d'exemple de la recherche, « ${exempleAttendu} », tient ENTIER dans son champ (mesuré dans sa police)`,
        !!t0.exemple && t0.exemple.texte === exempleAttendu && t0.exemple.tient, JSON.stringify(t0.exemple));
      await photoEcran(`site_bib_barres_tige_${nomF}.png`);
      if (tel) await photoFiche('site_bib_barres_tige_fiche_tel.png');
      // la fiche descendue (à côté : sa zone ; dessous : la page ou le cadre), puis une autre case : la fiche revient EN HAUT
      await g.evaluate(() => { const f = document.querySelector('#bib-tableau .brs-f'); if (getComputedStyle(f).overflowY !== 'visible') f.scrollTop = f.scrollHeight; });
      await choisir(g, '#bib-tableau td[data-sel=\'{"tige": "M20", "classe": "10.9"}\']', doigt);
      await g.waitForTimeout(120);
      const t1 = await etatBarres(g);
      textes.tige20 = await textesHorsDessin(g, '#bib-tableau');
      const [vue] = t1.dessins;
      verif(`barres ${nomF} : ${geste} sur la case M20 × 10.9 choisit la tige ET la classe — la case allumée 176,40 / 98,00, la fiche « Tige filetée M20 · classe 10.9 » montrée par son HAUT `
        + `(${place === 'À CÔTÉ du tableau' ? 'descendue avant, elle revient en haut' : 'la page descend jusqu\'à elle'}), « Traction ELU » 176,40 ; l'adresse garde les deux`,
        t1.q.tige === 'M20' && t1.q.classe === '10.9' && t1.cur === '176,4098,00' && t1.fiche === 'Tige filetée M20 · classe 10.9' && t1.vals[0]?.v === '176,40' && t1.enHaut && !t1.deborde,
        JSON.stringify({ q: t1.q, cur: t1.cur, fiche: t1.fiche, vals: t1.vals, enHaut: t1.enHaut, ficheHaut: t1.ficheHaut, zone: t1.zone, defile: t1.ficheDefile }));
      verif(`barres ${nomF} : le croquis de la tige M20 — la traction aux deux bouts et le cisaillement de part et d'autre du plan (4 pointes pleines VISIBLES, ≥ 6 px), « P = 2,5 » et « d = 20 », `
        + 'ses textes de 11 px au moins à l\'écran',
        !!vue && vue.id === 'brs_vue' && vue.pointes.filter((p) => p[0] === 'plein' && p[1] >= 6).length === 4 && vue.pointes.length === 4 && vue.textes.includes('P = 2,5')
        && vue.textes.includes('d = 20') && vue.textes.includes('traction') && vue.textes.includes('cisaillement') && vue.police >= 11, JSON.stringify(t1.dessins));
      // la recette « Vérifier mes efforts », saisie dans les champs (les valeurs attendues sont écrites ci-dessus)
      const ecartsT = [];
      for (const [tige, fv, ft, attendu, vd] of RECETTE_TIGE) {
        const ici = await etatBarres(g);
        if (ici.q.tige !== tige || ici.q.classe !== '8.8') await choisir(g, `#bib-tableau td[data-sel='{"tige": "${tige}", "classe": "8.8"}']`, doigt);
        await saisir(g, 'Fv', fv);
        await saisir(g, 'Ft', ft);
        const e = await etatBarres(g);
        if (JSON.stringify(e.ctl) !== JSON.stringify(attendu) || !e.verdict.startsWith(vd) || e.q.Fv === undefined) ecartsT.push({ tige, fv, ft, ctl: e.ctl, verdict: e.verdict });
      }
      verif(`barres ${nomF} : « Vérifier mes efforts », saisi dans les champs — M16 8.8, 30/45 → 0,853 conforme (courant) ; M20 8.8, 47,04/98,784 → 1,000 conforme (limite) ; `
        + '75/50 → 1,050 non conforme (dépassement) — le verdict nomme la tige', !ecartsT.length, JSON.stringify({ ecartsT }));
      // une saisie ne fait pas remonter la fiche (à côté du tableau : sa zone garde sa position, la clé de la barre est la même).
      // (Au PC, la fiche entière TIENT dans son cadre depuis que la bande est partie : rien ne défile — le volet « Références
      //  et hypothèses » ouvert la rend plus haute que son cadre, puis il est refermé.)
      if (PLACE_FICHE[nomF] === 'aCote') {
        const champFv = '#bib-tableau input[data-param="Fv"]';
        await choisir(g, '#bib-tableau [data-repli="brs-references"] .fo-repli-b', doigt);
        // (un défilement CONNU, 150 px : le champ y reste visible — le centrer ramenait la fiche en haut, mesuré le 02/12/2026)
        await g.evaluate(() => { const f = document.querySelector('#bib-tableau .brs-f'); f.scrollTop = Math.min(150, f.scrollHeight - f.clientHeight); });
        const avant = (await etatBarres(g)).ficheDefile;
        await g.fill(champFv, '70');
        await g.press(champFv, 'Enter');
        await calmeBib(g);
        const apres = await etatBarres(g);
        verif(`barres ${nomF} : une SAISIE dans l'outil ne fait pas remonter la fiche (la même barre : sa zone garde sa position, ${avant} px)`,
          avant > 0 && apres.ficheDefile > 0 && Math.abs(apres.ficheDefile - avant) <= 40 && apres.ctl.cisaillement === '0,744', JSON.stringify({ avant, apres: apres.ficheDefile, ctl: apres.ctl }));
        await choisir(g, '#bib-tableau [data-repli="brs-references"] .fo-repli-b', doigt);    // (refermé : il resterait ouvert d'une fiche à l'autre)
      }
      await g.screenshot({ path: path.join(OUT, `site_bib_barres_tige_verifier_${nomF}.png`), fullPage: tel });
      // un champ INCOMPLET : F_t,Ed seul — la traction se contrôle, le reste attend (un champ vide n'est pas 0)
      await saisir(g, 'Fv', '');
      await saisir(g, 'Ft', '45');
      const t2 = await etatBarres(g);
      verif(`barres ${nomF} : un champ INCOMPLET (F_t,Ed seul, M20 8.8) — la traction se contrôle (45 / 141,12 = 0,319), le cisaillement et l'interaction attendent, le verdict aussi`,
        t2.ctl.traction === '0,319' && t2.ctl.cisaillement === '—' && t2.ctl.interaction === '—' && /^En attente/.test(t2.verdict), JSON.stringify({ ctl: t2.ctl, verdict: t2.verdict }));
      // CHANGER DE BARRE après la saisie : 30 / 45 sur la M16 (conforme), puis la M12 — le verdict est celui de la M12
      await choisir(g, '#bib-tableau td[data-sel=\'{"tige": "M16", "classe": "8.8"}\']', doigt);
      await saisir(g, 'Fv', '30');
      const t3a = await etatBarres(g);
      await choisir(g, '#bib-tableau td[data-sel=\'{"tige": "M12", "classe": "8.8"}\']', doigt);
      const t3 = await etatBarres(g);
      verif(`barres ${nomF} : CHANGER DE BARRE après la saisie — 30 / 45 kN : « M16 8.8 conforme » (0,853), puis ${geste} sur M12 × 8.8 : « M12 8.8 non conforme » (1,589, écrit ici), `
        + 'les efforts gardés, aucun ancien verdict',
        t3a.verdict.startsWith('M16 8.8 conforme') && t3.fiche === 'Tige filetée M12 · classe 8.8' && t3.verdict.startsWith('M12 8.8 non conforme')
        && JSON.stringify(t3.ctl) === JSON.stringify(M12_3045) && !/M16/.test(t3.verdict) && t3.q.Fv === '30' && t3.q.Ft === '45', JSON.stringify({ a: t3a.verdict, b: t3.verdict, ctl: t3.ctl, q: t3.q }));
      await choisir(g, '#bib-barre .seg[data-param="filetage"] button[data-valeur="non_conforme"]', doigt);
      await choisir(g, '#bib-tableau td[data-sel=\'{"tige": "M20", "classe": "8.8"}\']', doigt);
      const t4 = await etatBarres(g);
      verif(`barres ${nomF} : filet « taillé · non conforme » — la case M20 × 8.8 vaut 0,85 × (141,12 / 94,08) = 119,95 / 79,97 (§3.6.1(3)), la fiche le dit sous ses résultats`,
        t4.q.filetage === 'non_conforme' && t4.cur === '119,9579,97' && t4.vals[0]?.v === '119,95' && t4.cond.some((x) => /× 0,85/.test(x)), JSON.stringify({ q: t4.q, cur: t4.cur, vals: t4.vals }));
      await choisir(g, '#bib-barre .seg[data-param="filetage"] button[data-valeur="roule"]', doigt);
      if (!doigt) {
        await g.focus('#bib-tableau td.cur');
        await g.keyboard.press('ArrowDown');
        await g.keyboard.press('Enter');
        await calmeBib(g);
        const k1 = await etatBarres(g);
        const focus = await g.evaluate(() => document.activeElement?.classList.contains('cur'));
        verif('barres pc : au CLAVIER (la matrice est un arrêt de tabulation) ↓ puis Entrée passe à M22 dans la même classe (8.8), la case allumée garde le focus',
          k1.q.tige === 'M22' && k1.q.classe === '8.8' && focus && k1.fiche === 'Tige filetée M22 · classe 8.8', JSON.stringify({ q: k1.q, focus }));
      } else {
        // la dernière ligne, M36, atteinte et choisie au doigt ; sa fiche montrée par son haut
        await choisir(g, '#bib-tableau td[data-sel=\'{"tige": "M36", "classe": "8.8"}\']', doigt);
        await g.waitForTimeout(120);
        const k2 = await etatBarres(g);
        verif(`barres ${nomF} : la dernière tige, M36 × 8.8, atteinte et choisie ${geste} — la case allumée, la fiche « Tige filetée M36 · classe 8.8 » montrée par son HAUT, « Traction ELU » 470,59`,
          k2.q.tige === 'M36' && k2.cur === '470,59313,73' && k2.fiche === 'Tige filetée M36 · classe 8.8' && k2.vals[0]?.v === '470,59' && k2.enHaut,
          JSON.stringify({ q: k2.q, cur: k2.cur, ficheHaut: k2.ficheHaut, zone: k2.zone, enHaut: k2.enHaut }));
      }
      // ---------------- la recherche
      await chercher(g, 'M20');
      const s1 = await etatBarres(g);
      verif(`barres ${nomF} : « M20 » cherché — la seule ligne M20, les sept classes ; la sélection suit (M20)`,
        s1.lignes.length === 1 && /^M20/.test(s1.lignes[0]) && s1.q.tige === 'M20' && s1.q.recherche === 'M20' && s1.fiche === 'Tige filetée M20 · classe 8.8', JSON.stringify({ lignes: s1.lignes, q: s1.q }));
      await chercher(g, '20 FA');
      const s2 = await etatBarres(g);
      verif(`barres ${nomF} : « 20 FA » cherché parmi les tiges — rien : la FICHE EST EFFACÉE (« Aucune barre choisie », aucune valeur, aucun croquis), la famille où il trouve `
        + '(« Tige de coffrage · 1 ») et « Effacer la recherche »',
        s2.vide === 'Aucune tige ne répond à « 20 FA »' && s2.offres.includes('Tige de coffrage · 1') && s2.offres.includes('Effacer la recherche')
        && /^Aucune barre choisie/.test(s2.ficheVide || '') && !s2.vals.length && !s2.dessins.length && s2.agrandir === 0 && !s2.bandeVue,
        JSON.stringify({ vide: s2.vide, offres: s2.offres, ficheVide: s2.ficheVide, vals: s2.vals }));
      await photoEcran(`site_bib_barres_vide_${nomF}.png`);
      // ---------------- Tige de coffrage : la proposition de la recherche l'ouvre
      await choisir(g, '#bib-tableau .brs-vide button[data-sel*="dywidag"]', doigt);
      const d1 = await etatBarres(g);
      verif(`barres ${nomF} : ${geste} sur « Tige de coffrage · 1 » ouvre la famille, la seule 20 FA 0105 choisie — UN résultat, « Charge admissible fabricant » 160 kN, `
        + 'à comparer à un effort de SERVICE, aucun effort tranchant sur la tige ; ni outil ni « Comparer » (un seul volet)',
        d1.famille === 'dywidag' && d1.q.article === '20 FA 0105' && d1.lignes.length === 1 && /^20 FA 0105/.test(d1.lignes[0]) && d1.fiche === 'DYWIDAG Threadbar 20 FA 0105'
        && JSON.stringify(d1.vals.map((k) => [k.lib, k.v])) === JSON.stringify([['Charge admissible fabricant', '160']])
        && d1.cond.some((x) => /à comparer à un effort de service/.test(x)) && d1.cond.some((x) => /^Aucun effort tranchant sur la tige/.test(x)) && lisible(d1, 1),
        JSON.stringify({ fiche: d1.fiche, vals: d1.vals, cond: d1.cond, replis: d1.replis }));
      await chercher(g, '');
      await choisir(g, '#bib-tableau tr[data-sel=\'{"article": "26 FA 0105"}\']', doigt);
      await g.waitForTimeout(120);
      const d2 = await etatBarres(g);
      textes.coffrage = await textesHorsDessin(g, '#bib-tableau');
      const [vd] = d2.dessins;
      verif(`barres ${nomF} : la recherche effacée, les huit références ; ${geste} sur 26 FA 0105 — 283 kN admissibles, l'avertissement : le montage est limité par ses accessoires (250 kN) ; `
        + 'le croquis : la traction SEULE (2 pointes pleines, aucune en tirets), Ø nominal et Ø sur filets, AUCUNE cote de pas ; la fiche montrée par son haut',
        d2.lignes.length === 8 && d2.q.article === '26 FA 0105' && d2.vals[0]?.v === '283' && d2.avert.some((a) => /limité par ses accessoires, moins forts que la tige \(283 kN\) : Écrous et manchons « 26 E… » : 250 kN/.test(a))
        && !!vd && vd.pointes.length === 2 && vd.pointes.every((p) => p[0] === 'plein' && p[1] >= 6) && !vd.textes.some((x) => /pas/.test(x))
        && vd.textes.some((x) => /^Ø nominal 26,5/.test(x)) && vd.textes.some((x) => /^Ø sur filets 31/.test(x)) && d2.enHaut && lisible(d2, 1),
        JSON.stringify({ lignes: d2.lignes.length, vals: d2.vals, avert: d2.avert, vd, enHaut: d2.enHaut }));
      await photoEcran(`site_bib_barres_coffrage_${nomF}.png`);
      if (tel) await photoFiche('site_bib_barres_coffrage_fiche_tel.png');
      // « Références et hypothèses » ouvert : « Max Load » sous son libellé d'origine, les liens de la brochure et du produit
      await choisir(g, '#bib-tableau [data-repli="brs-references"] .fo-repli-b', doigt);
      const d3 = await etatBarres(g);
      const texteVolet = await g.evaluate(() => (document.querySelector('#bib-tableau [data-repli="brs-references"] .fo-repli-c')?.textContent || '').replace(/\s+/g, ' '));
      verif(`barres ${nomF} : « Références et hypothèses » s'ouvre d'${geste} — « Max Load » 606 kN (libellé d'origine, pas un seuil), A · f_tk, les liens CLIQUABLES de la brochure et `
        + 'du produit (nouvel onglet), visibles',
        d3.replis['brs-references']?.ouvert && /« Max Load » — charge maximale publiée, pas un seuil/.test(texteVolet) && /606/.test(texteVolet)
        && d3.docs.length === 2 && d3.docs.every((x) => x.vu && x.cible === '_blank') && d3.docs[0].href === 'https://concrete.dywidag.com/en/files/dywidag-formties-brochure',
        JSON.stringify({ replis: d3.replis, docs: d3.docs }));
      await choisir(g, '#bib-tableau [data-repli="brs-references"] .fo-repli-b', doigt);         // (refermé : il resterait ouvert d'une fiche à l'autre)
      if (!doigt) {
        await g.focus('#bib-tableau tr.on');
        await g.keyboard.press('ArrowDown');
        await g.keyboard.press('Enter');
        await calmeBib(g);
        const k3 = await etatBarres(g);
        verif('barres pc : au CLAVIER dans la liste du coffrage, ↓ puis Entrée passe de 26 FA 0105 à la ligne suivante, 12 FS 0000 (MUKUSOL)', k3.q.article === '12 FS 0000' && /12 FS 0000$/.test(k3.fiche),
          JSON.stringify({ q: k3.q, fiche: k3.fiche }));
      }
      // ---------------- Fer à béton HA
      await choisir(g, '#bib-barre .seg[data-param="famille"] button[data-valeur="fer"]', doigt);
      const f0 = await etatBarres(g);
      textes.fer = await textesHorsDessin(g, '#bib-tableau');
      const [vf] = f0.dessins;
      verif(`barres ${nomF} : « Fer à béton HA » — la fiche « Fer à béton HA BE 500 S · Ø 16 » : « Section nominale » 201,06 mm² et « Traction ELU » 87,42 kN en gros ; `
        + '« Sous réserve d\'un ancrage suffisant » et « Vérifier l\'ancrage · Ø 16 » dessous ; ni champ d\'ancrage ni joint de reprise ; le croquis : la traction seule, « Ø 16 nominal »',
        f0.famille === 'fer' && f0.fiche === 'Fer à béton HA BE 500 S · Ø 16'
        && JSON.stringify(f0.vals.map((k) => [k.lib, k.v])) === JSON.stringify([['Section nominale', '201,06'], ['Traction ELU', '87,42']])
        && /^Sous réserve d'un ancrage suffisant/.test(f0.cond[0] || '') && f0.lien?.texte === 'Vérifier l\'ancrage · Ø 16'
        && !f0.champs.some((p) => ['cas', 'surface', 'alpha', 'beton', 'adherence'].includes(p)) && !!vf && vf.pointes.length === 2 && vf.textes.includes('Ø 16 nominal')
        && lisible(f0, 2), JSON.stringify({ fiche: f0.fiche, vals: f0.vals, cond: f0.cond, lien: f0.lien, champs: f0.champs, vf }));
      // « Comparer les valeurs » : replié au chargement, ouvert d'un geste — l'ELU et l'admissible Bureau, l'effort de chacune
      await choisir(g, '#bib-tableau [data-repli="brs-comparer"] .fo-repli-b', doigt);
      const f1 = await etatBarres(g);
      verif(`barres ${nomF} : « Comparer les valeurs » s'ouvre d'${geste} — « Résistance ELU » 87,42 kN (à comparer à un effort de calcul ELU) et « Admissible Bureau » 67,02 kN `
        + '(A_s · 500 / 1,5, à comparer à un effort de SERVICE)',
        f1.replis['brs-comparer']?.ouvert && JSON.stringify(f1.cmp) === JSON.stringify([['Résistance ELU', '87,42', 'à comparer à un effort de calcul ELU de traction'],
          ['Admissible Bureau', '67,02', 'à comparer à un effort de service (non pondéré) de traction']]), JSON.stringify({ replis: f1.replis, cmp: f1.cmp }));
      await g.screenshot({ path: path.join(OUT, `site_bib_barres_fer_comparer_${nomF}.png`), fullPage: tel });
      await choisir(g, '#bib-tableau [data-repli="brs-comparer"] .fo-repli-b', doigt);
      await photoEcran(`site_bib_barres_fer_${nomF}.png`);
      if (tel) await photoFiche('site_bib_barres_fer_fiche_tel.png');
      // « Agrandir » (la seule commande d'agrandissement, sur le croquis) : les dessins en grand, chaque texte dans son SVG
      await choisir(g, '#bib-tableau .brs-croquis [data-pourquoi]', doigt);
      await g.waitForTimeout(150);
      const ag = await g.evaluate(() => { const p = document.getElementById('bib-pourquoi');
        return { ouvert: !p.hidden && p.checkVisibility(), dessins: [...p.querySelectorAll('svg.bbl-svg')].filter((s) => s.checkVisibility()).length,
          titre: (p.querySelector('.bib-pq-h b')?.textContent || '').trim() }; });
      textes.agrandir = await textesHorsDessin(g, '#bib-pourquoi');
      verif(`barres ${nomF} : « Agrandir » (sur le croquis) ouvre les dessins en grand — « Croquis — Fer à béton HA BE 500 S · Ø 16 », la vue et la coupe`,
        ag.ouvert && ag.dessins === 2 && ag.titre === 'Croquis — Fer à béton HA BE 500 S · Ø 16', JSON.stringify(ag));
      await g.screenshot({ path: path.join(OUT, `site_bib_barres_agrandir_${nomF}.png`) });
      if (doigt) await g.tap('#bib-pourquoi [data-fermer-pourquoi]'); else await g.keyboard.press('Escape');
      await g.waitForTimeout(100);
      verif(`barres ${nomF} : chaque TEXTE des dessins tient dans son SVG, à 2 px au moins du bord (getBBox contre la viewBox) — M16 à l'ouverture, M20, 26 FA 0105, Ø 16, « Agrandir »`,
        Object.values(textes).every((x) => x.n >= 2 && !x.hors.length), JSON.stringify(textes));
      // ---------------- « Vérifier l'ancrage » : l'outil des ancrages, au même Ø
      const lienA = new URLSearchParams(((f0.lien && f0.lien.href) || '').split('?')[1] || '');
      await choisir(g, '#bib-tableau .brs-f a.brs-ancrage', doigt);
      await attendreBib(g);
      const an = await g.evaluate(() => ({ page: location.pathname, q: Object.fromEntries(new URLSearchParams(location.search)), titre: (document.getElementById('bib-titre')?.textContent || '').trim(),
        v: ((document.querySelector('#bib-bande .bib-val') || {}).textContent || '').replace(/\s/g, '') }));
      verif(`barres ${nomF} : « Vérifier l'ancrage · Ø 16 » ouvre l'outil des ancrages de la Bibliothèque Béton armé, Ø 16 et f_yk = 500 présélectionnés, une longueur affichée`,
        lienA.get('rubrique') === 'ancrages' && lienA.get('phi') === '16' && lienA.get('fyk') === '500' && /bibliotheque-beton/.test(an.page)
        && an.q.rubrique === 'ancrages' && an.q.phi === '16' && an.q.fyk === '500' && /\d/.test(an.v), JSON.stringify({ lien: f0.lien, an }));
      // ---------------- une adresse du fer, rechargée
      await g.goto(`${BASE}/bibliotheque-acier?rubrique=barres&famille=fer&phi=20`);
      await attendreBib(g);
      const r1 = await etatBarres(g);
      await g.reload();
      await attendreBib(g);
      const r2 = await etatBarres(g);
      verif(`barres ${nomF} : une adresse (fer Ø 20) ouvre cette fiche (« Traction ELU » 136,59 kN) ; rechargée, la même`,
        r1.fiche === 'Fer à béton HA BE 500 S · Ø 20' && r1.vals[1]?.v === '136,59' && /^20/.test(r1.on) && r2.fiche === r1.fiche && r2.on === r1.on
        && JSON.stringify(r2.vals) === JSON.stringify(r1.vals), JSON.stringify({ r1: [r1.fiche, r1.vals], r2: [r2.fiche, r2.vals, r2.q] }));
      verif(`barres ${nomF} : aucune erreur JavaScript`, g.erreurs.length === 0, g.erreurs.join(' | ').slice(0, 300));
      await c.close();
    }

    // une ANCIENNE note du Catalogue des profilés (module masqué depuis BIB5) s'ouvre encore : « Reprendre » la propose à
    // l'accueil, sa page la rouvre, son moteur la relit (le profilé ouvert, sa recherche)
    {
      const c = await b.newContext({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 2 });
      const g = await c.newPage();
      g.erreurs = [];
      g.on('pageerror', (e) => g.erreurs.push(e.message));
      await g.goto(`${BASE}/index.html`);
      await g.evaluate(() => {
        const notes = JSON.parse(localStorage.getItem('stab.notes.v1') || '{}');
        notes['ancien-catalogue'] = { id: 'ancien-catalogue', module: 'catalogue', nom: 'Ancienne note du catalogue', chantier: 'Essai BIB5', dossier: '', indice: '',
          cree: Date.now(), modifie: Date.now(), resume: null, vignette: '',
          etat: { version: 1, recherches: [{ nom: 'Poteaux HEB', recherche: 'HEB 3', fiche: 'HEB 300' }], actif: 0 } };
        localStorage.setItem('stab.notes.v1', JSON.stringify(notes));
      });
      await g.reload();
      await g.waitForTimeout(300);
      const lien = await g.$eval('#recentes', (r) => [...r.querySelectorAll('a')].map((a) => a.getAttribute('href')).find((h) => /note=ancien-catalogue/.test(h)) || '');
      await g.goto(`${BASE}/${lien}`);
      await pretEcran(g);
      await g.waitForFunction(() => { const r = document.getElementById('resultat'); return r && !r.querySelector('.attente') && /HEB 300/.test(r.textContent); }, null, { timeout: 60000 }).catch(() => {});
      const o = await g.evaluate((erreur) => ({ erreur, resultat: /HEB 300/.test(document.getElementById('resultat').textContent),
        lignes: document.querySelectorAll('.cat-t tbody tr').length, nom: document.getElementById('nom-note')?.value }), !!(await echecEcran(g)));
      verif('catalogue masqué : une ancienne note du Catalogue des profilés est proposée par « Reprendre » et s\'ouvre encore dans sa page (HEB 300 ouvert, le tableau, son nom)',
        /^catalogue-profiles\?note=ancien-catalogue$/.test(lien) && !o.erreur && o.resultat && o.lignes > 0 && o.nom === 'Ancienne note du catalogue' && !g.erreurs.length,
        JSON.stringify({ lien, o, erreurs: g.erreurs }));
      await g.screenshot({ path: path.join(OUT, 'site_catalogue_ancienne_note.png') });
      await c.close();
    }
    // (01/12/2026) au TÉLÉPHONE, la barre du bas reste au bas de l'écran quand la PAGE défile : une règle commune aux trois
    // bibliothèques (css/bibliotheque.css, .bib { flex: 1 0 auto }) ; sans elle, la grille gardait la hauteur de l'écran et
    // la barre remontait avec le bord de .main (mesuré le 01/12/2026 : 663 px au lieu de 782 sur Béton · Enrobages, 906 px
    // dans la fiche d'un boulon). La page Autres a le même contrôle dans sa partie.
    {
      const c = await b.newContext({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 2, isMobile: true, hasTouch: true });
      const g = await c.newPage();
      for (const [adr, nom] of [['bibliotheque-beton?rubrique=enrobages', 'Béton · Enrobages'], ['bibliotheque-beton?rubrique=hourdis', 'Béton · Hourdis'],
        ['bibliotheque-acier?rubrique=profils', 'Acier · Profilés'], ['bibliotheque-acier?rubrique=boulons', 'Acier · Boulons'],
        ['bibliotheque-acier?rubrique=barres&famille=fer', 'Acier · Barres (fer à béton)']]) {
        if (ACIER_SEUL && !adr.startsWith('bibliotheque-acier')) continue;
        await g.goto(`${BASE}/${adr}`);
        await attendreBib(g);
        const nav = await g.evaluate(async () => {
          const max = document.documentElement.scrollHeight - innerHeight;
          window.scrollTo({ top: Math.min(600, Math.max(0, max)), behavior: 'instant' });
          await new Promise((ok) => requestAnimationFrame(() => requestAnimationFrame(ok)));
          const rn = document.querySelector('.mnav').getBoundingClientRect();
          return { max: Math.round(max), defile: Math.round(scrollY), haut: Math.round(rn.top), bas: Math.round(rn.bottom), ecran: innerHeight };
        });
        verif(`bibliothèque ${nom} · téléphone : la page défilée de ${nav.defile} px, la barre du bas reste au bas de l'écran (${nav.haut}–${nav.bas} px pour ${nav.ecran})`,
          nav.defile >= Math.min(150, nav.max) && Math.abs(nav.bas - nav.ecran) <= 1, JSON.stringify(nav));
      }
      await c.close();
    }
  }

  // ---------------------------------------------- la Bibliothèque « Autres » (docs/site/BIBLIOTHEQUE_AUTRES.md) : trois OUTILS
  // Le cadre ne porte pas un tableau mais un outil de RDM : le dessin, les données, les résultats, la feuille de calcul.
  // Aux quatre formats, CE QUE L'ŒIL VOIT : rien ne dépasse de l'écran (le tableau des résultats des Sections portait la
  // page à 482 px pour 390, le 11/11/2026) ; le dessin se voit et ses textes font 10 px au moins À L'ÉCRAN (ils en
  // faisaient 6 à 8 : un plan de 640 unités réduit à 360 px) ; au doigt, toute cible fait 40 px au moins et ce qui se
  // glisse ne fait pas défiler la page ; la bande dit une valeur. Filtre « bibliotheque » ou, seul, « bibliotheque_autres ».
  // Puis les GESTES (PC) : glisser un élément de la
  // section, une charge de la poutre, cliquer un bord de la plaque, un cas REFUSÉ sans valeur, la feuille à l'impression.
  // Depuis le 01/12/2026 (les deux vues, BIBLIOTHEQUE_AUTRES.md § 9), aux QUATRE formats : le Formulaire au départ (Poutres,
  // Plaques), chaque fiche mesurée comme un outil, une fiche par son lien direct, « Ouvrir ce cas dans le calculateur », la
  // saisie gardée d'une vue à l'autre, une ancienne adresse qui ouvre Calculer, l'impression d'une fiche sans saisie, la
  // sélection d'une pièce de section sur le dessin (son panneau seul, à l'écran).
  if (!FILTRE || ['bibliotheque', 'bibliotheque_autres'].includes(FILTRE)) {
    const OUTILS = [['poutres', /kN·m/], ['plaques', /mm/], ['sections', /cm⁴/]];
    const attendreAutres = async (pg) => {
      await pretEcran(pg);
      await pg.waitForFunction(() => {
        const c = document.getElementById('bib-corps');
        return c && c.getAttribute('aria-busy') !== 'true' && document.querySelector('#bib-tableau .rdm');
      }, null, { timeout: 240000 });
    };
    const calmeAutres = async (pg) => { await pg.waitForTimeout(80); await attendreAutres(pg); await pg.waitForTimeout(120); };
    const adresse = (pg) => pg.evaluate(() => Object.fromEntries(new URLSearchParams(location.search)));
    const mesureAutres = (pg, large) => pg.evaluate((large) => {
      const vis = (e) => !!e && e.checkVisibility({ visibilityProperty: true, opacityProperty: true });
      // ce qui dépasse de l'écran sans qu'un ancêtre qui défile (et tient, lui, dans l'écran) ne l'excuse
      const hors = [];
      for (const e of document.querySelectorAll('#bib-corps *')) {
        if (!vis(e)) continue;
        const r = e.getBoundingClientRect();
        if (!r.width || r.right <= large + 1) continue;
        let q = e.parentElement, excuse = false;
        while (q && q !== document.body) {
          if (/auto|scroll|hidden/.test(getComputedStyle(q).overflowX) && q.getBoundingClientRect().right <= large + 1) { excuse = true; break; }
          q = q.parentElement;
        }
        if (!excuse) hors.push(`${e.tagName.toLowerCase()}.${String(e.getAttribute('class') || '').slice(0, 24)} → ${Math.round(r.right)}`);
      }
      const svg = document.querySelector('#bib-tableau .rdm-svg');
      const rs = svg ? svg.getBoundingClientRect() : { width: 0, height: 0 };
      const k = svg ? rs.width / svg.viewBox.baseVal.width : 0;
      const textes = svg ? [...svg.querySelectorAll('text')].filter(vis).map((t) => [t.textContent.trim().slice(0, 16), +(parseFloat(getComputedStyle(t).fontSize) * k).toFixed(1)]) : [];
      const cibles = [...document.querySelectorAll('#bib-tableau button, #bib-tableau .field')].filter(vis)
        .map((e) => [(e.textContent || e.getAttribute('aria-label') || '').trim().slice(0, 14), Math.round(e.getBoundingClientRect().height)]);
      const prises = [...document.querySelectorAll('#bib-tableau [data-glisser]')].filter(vis).map((e) => getComputedStyle(e).touchAction);
      const res = document.querySelector('#bib-tableau .rdm-res');
      // ce qui dépasse de SA COLONNE (le dessin, les données, la feuille) sans être dans un cadre qui défile seul : à la
      // tablette en paysage, le tableau des résultats des Sections sortait de 132 px de sa colonne — la remarque de droite
      // était coupée et le cadre entier défilait en largeur (vu sur une photo le 11/11/2026 ; « rien ne dépasse de l'écran »
      // l'excusait, le cadre étant lui-même dans l'écran)
      const colonne = [];
      for (const col of document.querySelectorAll('#bib-tableau .rdm > .rdm-g, #bib-tableau .rdm > .rdm-d, #bib-tableau .rdm > .rdm-f')) {
        const rc = col.getBoundingClientRect();
        for (const e of col.querySelectorAll('*')) {
          if (!vis(e)) continue;
          const r = e.getBoundingClientRect();
          if (!r.width || r.right <= rc.right + 1) continue;
          let q = e.parentElement, excuse = false;
          while (q && q !== col) { if (/auto|scroll/.test(getComputedStyle(q).overflowX)) { excuse = true; break; } q = q.parentElement; }
          if (!excuse) colonne.push(`${col.className.split(' ')[0]} › ${e.tagName.toLowerCase()}.${String(e.getAttribute('class') || '').slice(0, 18)} +${Math.round(r.right - rc.right)}`);
        }
      }
      const cadre = document.getElementById('bib-tableau');
      return { page: document.documentElement.scrollWidth, hors: hors.slice(0, 6), colonne: colonne.slice(0, 5), nColonne: colonne.length,
        defileX: cadre.scrollWidth > cadre.clientWidth + 1,
        svg: [Math.round(rs.width), Math.round(rs.height)], svgVisible: vis(svg), nTextes: textes.length,
        petits: textes.filter((t) => t[1] < 10), basses: cibles.filter((c) => c[1] < 40).slice(0, 6), nCibles: cibles.length,
        prises: prises.length, prisesLibres: prises.filter((t) => t !== 'none').length,
        lignes: res && vis(res) ? res.querySelectorAll('tr').length : 0, feuille: document.querySelectorAll('#bib-tableau .rdm-fc tr').length,
        valeur: (document.querySelector('.bib-val') || {}).textContent || '', titre: document.getElementById('bib-titre').textContent,
        menu: [...document.querySelectorAll('.bib-m')].filter(vis).length, allume: (document.querySelector('.bib-m.on') || {}).dataset?.rubrique };
    }, large);
    // ---- les DEUX VUES (01/12/2026, docs/site/BIBLIOTHEQUE_AUTRES.md § 9) : « Formulaire » (les fiches) et « Calculer ».
    // Poutres et Plaques s'ouvrent sur le Formulaire (« Formulaire comme accès initial ») ; Sections sur son constructeur.
    // Une FICHE se mesure comme un outil — ce que l'œil voit : son titre, son schéma (textes de 10 px au moins), rien qui
    // dépasse de l'écran ni de sa colonne (le choix, la fiche), des cibles de 40 px au doigt — et, au téléphone, la fiche
    // COMMENCE dans le premier écran (les étapes du choix sont des rangées qui défilent en largeur).
    const cliquerVue = async (pg, v) => { await pg.locator(`.bib-barre .rdm-vues button[data-valeur="${v}"]`).click(); await calmeAutres(pg); };
    const mesureFiche = (pg, large) => pg.evaluate((large) => {
      const vis = (e) => !!e && e.checkVisibility({ visibilityProperty: true, opacityProperty: true });
      const fiche = document.querySelector('#bib-tableau .fo-fiche');
      const h2 = fiche ? fiche.querySelector('h2') : null;
      const hors = [];
      for (const e of document.querySelectorAll('#bib-corps *')) {
        if (!vis(e)) continue;
        const r = e.getBoundingClientRect();
        if (!r.width || r.right <= large + 1) continue;
        let q = e.parentElement, excuse = false;
        while (q && q !== document.body) {
          if (/auto|scroll|hidden/.test(getComputedStyle(q).overflowX) && q.getBoundingClientRect().right <= large + 1) { excuse = true; break; }
          q = q.parentElement;
        }
        if (!excuse) hors.push(`${e.tagName.toLowerCase()}.${String(e.getAttribute('class') || '').slice(0, 24)} → ${Math.round(r.right)}`);
      }
      const colonne = [];
      for (const col of document.querySelectorAll('#bib-tableau .rdm-fo > .fo-choix, #bib-tableau .rdm-fo > .fo-fiche')) {
        const rc = col.getBoundingClientRect();
        for (const e of col.querySelectorAll('*')) {
          if (!vis(e)) continue;
          const r = e.getBoundingClientRect();
          if (!r.width || r.right <= rc.right + 1) continue;
          let q = e.parentElement, excuse = false;
          while (q && q !== col) { if (/auto|scroll/.test(getComputedStyle(q).overflowX)) { excuse = true; break; } q = q.parentElement; }
          if (!excuse) colonne.push(`${col.className.split(' ')[0]} › ${e.tagName.toLowerCase()}.${String(e.getAttribute('class') || '').slice(0, 18)} +${Math.round(r.right - rc.right)}`);
        }
      }
      const svg = fiche ? fiche.querySelector('.rdm-svg') : null;
      const rs = svg ? svg.getBoundingClientRect() : { width: 0, height: 0 };
      const k = svg ? rs.width / svg.viewBox.baseVal.width : 0;
      const textes = svg ? [...svg.querySelectorAll('text')].filter(vis).map((t) => [t.textContent.trim().slice(0, 16), +(parseFloat(getComputedStyle(t).fontSize) * k).toFixed(1)]) : [];
      const cibles = [...document.querySelectorAll('#bib-tableau button, #bib-tableau .field')].filter(vis)
        .map((e) => [(e.textContent || e.getAttribute('aria-label') || '').trim().slice(0, 14), Math.round(e.getBoundingClientRect().height)]);
      const cadre = document.getElementById('bib-tableau');
      // la PREMIÈRE FORMULE de la fiche (une ligne de formule ou un tableau de coefficients), là où l'œil la voit : dans le
      // cadre ET dans l'écran (sa première ligne entière), et c'est bien elle qu'on voit à cet endroit (rien par-dessus)
      const prem = fiche ? fiche.querySelector('.fo-f, .fo-tab') : null;
      let premiere = null;
      if (prem && vis(prem)) {
        const rp = prem.getBoundingClientRect(), rc = cadre.getBoundingClientRect();
        const ici = document.elementFromPoint(rp.left + Math.min(24, rp.width / 2), rp.top + Math.min(14, rp.height / 2));
        premiere = { haut: Math.round(rp.top), bas: Math.round(rp.top + Math.min(rp.height, 48)), cadre: [Math.round(rc.top), Math.round(rc.bottom)], ecran: innerHeight,
          dessus: !!ici && prem.contains(ici), texte: prem.textContent.replace(/\s+/g, ' ').trim().slice(0, 36) };
      }
      // une étape de DEUX choix (Chargement, Variante) : l'écart vertical entre ses deux choix — 0 s'ils sont côte à côte
      const paires = [...document.querySelectorAll('#bib-tableau .fo-etape')]
        .map((e) => [...e.querySelectorAll('.fo-o')].filter(vis).map((o) => Math.round(o.getBoundingClientRect().top)))
        .filter((t) => t.length === 2).map((t) => Math.abs(t[0] - t[1]));
      return { titre: h2 ? h2.textContent.trim() : '', titreVu: vis(h2), titreY: h2 ? Math.round(h2.getBoundingClientRect().top) : null, paires, premiere,
        onglet: (document.querySelector('.bib-barre .rdm-vues button.on') || {}).dataset?.valeur || '', etapes: document.querySelectorAll('#bib-tableau .fo-etape').length,
        choix: [...document.querySelectorAll('#bib-tableau .fo-o')].filter(vis).length, formules: [...document.querySelectorAll('#bib-tableau .fo-f')].filter(vis).length,
        page: document.documentElement.scrollWidth, hors: hors.slice(0, 6), colonne: colonne.slice(0, 5), nColonne: colonne.length,
        defileX: cadre.scrollWidth > cadre.clientWidth + 1, svg: [Math.round(rs.width), Math.round(rs.height)], svgVisible: vis(svg), nTextes: textes.length,
        petits: textes.filter((t) => t[1] < 10), basses: cibles.filter((c) => c[1] < 40).slice(0, 6), nCibles: cibles.length,
        valeur: (document.querySelector('.bib-val') || {}).textContent || '', texte: fiche ? fiche.textContent.replace(/\s+/g, ' ') : '' };
    }, large);
    // (retour du propriétaire, 01/12/2026 : « je ne vois pas les formules ») — au PC, la première formule se voit sans défiler
    const premiereVue = (f) => !!f.premiere && f.premiere.dessus && f.premiere.haut >= f.premiere.cadre[0] && f.premiere.bas <= Math.min(f.premiere.cadre[1], f.premiere.ecran);
    const verifFiche = async (pg, r, nomF, w, h, doigt, titre) => {
      const f = await mesureFiche(pg, w);
      if (nomF === 'pc') verif(`bibliothèque autres pc · ${r} · Formulaire : la première formule (« ${f.premiere ? f.premiere.texte : '—'} ») se voit SANS DÉFILER à ${w} × ${h} — à ${f.premiere ? f.premiere.haut : '?'} px, dans le cadre et dans l'écran`,
        premiereVue(f), JSON.stringify(f.premiere));
      verif(`bibliothèque autres ${nomF} · ${r} · Formulaire : l'onglet « Formulaire » est allumé, le choix visuel (${f.etapes} étape(s), ${f.choix} choix) et la fiche « ${f.titre} » se voient`,
        f.onglet === 'formulaire' && f.titreVu && titre.test(f.titre) && f.etapes >= 1 && f.choix >= 2, JSON.stringify({ onglet: f.onglet, titre: f.titre, etapes: f.etapes, choix: f.choix }));
      // (01/12/2026 : aux deux tablettes, « Ponctuelle » passait sous « Répartie », « Centrée » sous « À la distance a »)
      if (f.paires.length) verif(`bibliothèque autres ${nomF} · ${r} · Formulaire : les deux choix de chacune des ${f.paires.length} étapes qui en ont deux (Chargement, Variante) sont côte à côte`,
        f.paires.every((d) => d <= 2), JSON.stringify(f.paires));
      verif(`bibliothèque autres ${nomF} · ${r} · Formulaire : rien ne dépasse de l'écran (${w} px) ni de sa colonne (le choix, la fiche), le cadre ne défile pas en largeur`,
        f.page <= w + 1 && !f.hors.length && !f.nColonne && !f.defileX, JSON.stringify({ page: f.page, hors: f.hors, colonne: f.colonne, defileX: f.defileX }));
      verif(`bibliothèque autres ${nomF} · ${r} · Formulaire : le dessin de la fiche se voit (${f.svg.join(' × ')} px) et chacun de ses ${f.nTextes} textes fait 10 px au moins à l'écran`,
        f.svgVisible && f.svg[0] >= 280 && f.svg[1] >= 120 && f.nTextes >= 4 && !f.petits.length, JSON.stringify({ svg: f.svg, petits: f.petits }));
      verif(`bibliothèque autres ${nomF} · ${r} · Formulaire : ${f.formules} formules écrites, un exemple numérique, la bande dit une valeur (${f.valeur.trim()})`,
        f.formules >= 5 && /Exemple numérique/.test(f.texte) && /\d/.test(f.valeur), JSON.stringify({ formules: f.formules, v: f.valeur }));
      if (nomF === 'tel') verif(`bibliothèque autres tel · ${r} · Formulaire : la fiche commence dans le premier écran (son titre à ${f.titreY} px pour ${h})`,
        f.titreY !== null && f.titreY > 0 && f.titreY < h - 60, String(f.titreY));
      if (doigt) verif(`bibliothèque autres ${nomF} · ${r} · Formulaire : au doigt, chacune des ${f.nCibles} cibles (choix, boutons) fait 40 px de haut au moins`,
        f.nCibles >= 5 && !f.basses.length, JSON.stringify(f.basses));
      await pg.screenshot({ path: path.join(OUT, `site_bib_autres_${r}_formulaire_${nomF}.png`) });
      // le domaine, la convention et la légende : un bloc REPLIÉ sous les formules — fermé au départ, ouvert d'un geste, refermé
      const repli = () => pg.evaluate(() => {
        const vis = (e) => !!e && e.checkVisibility({ visibilityProperty: true, opacityProperty: true });
        const b = document.querySelector('.fo-fiche .fo-repli-b'), c = document.querySelector('.fo-fiche .fo-repli-c');
        const fs = [...document.querySelectorAll('.fo-fiche .fo-f, .fo-fiche .fo-tab')];
        return { bouton: vis(b), haut: b ? Math.round(b.getBoundingClientRect().height) : 0, ouvert: vis(c), aria: b ? b.getAttribute('aria-expanded') : null,
          h: c && vis(c) ? Math.round(c.getBoundingClientRect().height) : 0,
          // il vient APRÈS les formules (le schéma et les formules d'abord) et avant l'exemple
          apres: !!b && fs.length > 0 && !!(fs[0].compareDocumentPosition(b) & Node.DOCUMENT_POSITION_FOLLOWING),
          avantEx: !!b && !!document.querySelector('.fo-fiche .fo-ex') && !!(b.compareDocumentPosition(document.querySelector('.fo-fiche .fo-ex')) & Node.DOCUMENT_POSITION_FOLLOWING) };
      });
      const geste = (s) => (doigt ? pg.locator(s).tap() : pg.locator(s).click());
      const r0 = await repli();
      await geste('.fo-fiche .fo-repli-b');
      const r1 = await repli();
      await geste('.fo-fiche .fo-repli-b');
      const r2 = await repli();
      verif(`bibliothèque autres ${nomF} · ${r} · Formulaire : le domaine (ou le repère), les conventions et la légende sont REPLIÉS sous les formules — fermés au départ, ouverts d'un ${doigt ? 'toucher' : 'clic'} (${r1.h} px), refermés`,
        r0.bouton && !r0.ouvert && r0.aria === 'false' && r0.apres && r0.avantEx && r0.haut >= (doigt ? 40 : 30) && r1.ouvert && r1.aria === 'true' && r1.h > 60
        && !r2.ouvert && r2.aria === 'false', JSON.stringify({ r0, r1, r2 }));
      if (nomF === 'tel') {
        // la barre du bas reste EN BAS quand la PAGE défile (01/12/2026 : la bibliothèque gardait la hauteur de l'écran,
        // son contenu débordait, et la barre — collante dans .main — remontait avec le bord de .main, au milieu de l'écran)
        const nav = await pg.evaluate(async () => {
          window.scrollTo({ top: 600, behavior: 'instant' });
          await new Promise((ok) => requestAnimationFrame(() => requestAnimationFrame(ok)));
          const rn = document.querySelector('.mnav').getBoundingClientRect();
          const out = { scrollY: Math.round(scrollY), haut: Math.round(rn.top), bas: Math.round(rn.bottom), ecran: innerHeight };
          window.scrollTo({ top: 0, behavior: 'instant' });
          return out;
        });
        verif(`bibliothèque autres tel · ${r} · Formulaire : la page défilée de ${nav.scrollY} px, la barre du bas reste au bas de l'écran (${nav.haut}–${nav.bas} px pour ${nav.ecran})`,
          nav.scrollY >= 300 && Math.abs(nav.bas - nav.ecran) <= 1, JSON.stringify(nav));
      }
      return f;
    };
    const TITRES_FICHE = { poutres: /^Deux appuis · charge ponctuelle$/, plaques: /quatre bords simplement appuyés/, sections: /^Formules de section$/ };
    for (const [nomF, w, h, tel] of FORMATS_BIB) {
      const doigt = nomF !== 'pc';                         // tablettes et téléphone : l'écran se touche (pointer: coarse)
      const c = await b.newContext({ viewport: { width: w, height: h }, deviceScaleFactor: 2, isMobile: tel, hasTouch: doigt });
      const g = await c.newPage();
      g.erreurs = [];
      g.on('pageerror', (e) => g.erreurs.push(e.message));
      g.on('console', (m) => { if (m.type() === 'error') g.erreurs.push(m.text().slice(0, 300)); });
      await g.goto(`${BASE}/bibliotheque-autres`);
      await attendreAutres(g);
      for (const [r, unite] of OUTILS) {
        await g.click(`.bib-m[data-rubrique="${r}"]`);
        await calmeAutres(g);
        // la vue de départ : le Formulaire pour Poutres et Plaques, le constructeur pour Sections (le harnais SUIT : avant le
        // 01/12/2026, chaque rubrique s'ouvrait sur son outil)
        const v0 = (await adresse(g)).vue;
        verif(`bibliothèque autres ${nomF} · ${r} : la rubrique s'ouvre sur ${r === 'sections' ? 'son constructeur (Calculer)' : 'le Formulaire'} et l'adresse le dit (vue=${v0})`,
          v0 === (r === 'sections' ? 'calculer' : 'formulaire'), String(v0));
        if (r !== 'sections') {
          await verifFiche(g, r, nomF, w, h, doigt, TITRES_FICHE[r]);
          await cliquerVue(g, 'calculer');
        }
        const m = await mesureAutres(g, w);
        const url = new URL(g.url());
        verif(`bibliothèque autres ${nomF} · ${r} : l'outil s'ouvre, son titre, son adresse (?rubrique=${r}), les trois entrées du menu et la sienne allumée`,
          m.titre.length > 3 && url.searchParams.get('rubrique') === r && m.menu === 3 && m.allume === r, JSON.stringify({ t: m.titre, u: url.search, menu: m.menu, on: m.allume }));
        verif(`bibliothèque autres ${nomF} · ${r} : rien ne dépasse de l'écran (${w} px)`, m.page <= w + 1 && !m.hors.length, JSON.stringify({ page: m.page, hors: m.hors }));
        verif(`bibliothèque autres ${nomF} · ${r} : rien ne dépasse de sa colonne (dessin, données et résultats, feuille) et le cadre ne défile pas en largeur`,
          !m.nColonne && !m.defileX, JSON.stringify({ n: m.nColonne, colonne: m.colonne, defileX: m.defileX }));
        verif(`bibliothèque autres ${nomF} · ${r} : le dessin se voit (${m.svg.join(' × ')} px) et chacun de ses ${m.nTextes} textes fait 10 px au moins à l'écran`,
          m.svgVisible && m.svg[0] >= 300 && m.svg[1] >= 150 && m.nTextes >= 4 && !m.petits.length, JSON.stringify({ svg: m.svg, petits: m.petits }));
        verif(`bibliothèque autres ${nomF} · ${r} : les résultats (${m.lignes} lignes) et la feuille de calcul (${m.feuille} lignes) sont là ; la bande dit une valeur (${m.valeur.trim()})`,
          m.lignes >= 3 && m.feuille >= 8 && /\d/.test(m.valeur) && unite.test(m.valeur), JSON.stringify({ l: m.lignes, f: m.feuille, v: m.valeur }));
        if (doigt) {
          verif(`bibliothèque autres ${nomF} · ${r} : au doigt, chacune des ${m.nCibles} cibles (boutons, champs) fait 40 px de haut au moins`,
            m.nCibles >= 5 && !m.basses.length, JSON.stringify(m.basses));
          if (r !== 'plaques') verif(`bibliothèque autres ${nomF} · ${r} : ce qui se glisse sur le dessin (${m.prises}) ne fait pas défiler la page sous le doigt (touch-action: none)`,
            m.prises >= 1 && m.prisesLibres === 0, JSON.stringify({ prises: m.prises, libres: m.prisesLibres }));
        }
        await g.screenshot({ path: path.join(OUT, `site_bib_autres_${r}_${nomF}.png`) });
        if (r === 'sections') {
          // la fiche « Formules de section », puis le retour au constructeur : la section n'a pas bougé
          const avant = await adresse(g);
          await cliquerVue(g, 'formulaire');
          await verifFiche(g, r, nomF, w, h, doigt, TITRES_FICHE[r]);
          await cliquerVue(g, 'calculer');
          const apres = await adresse(g);
          verif(`bibliothèque autres ${nomF} · sections : constructeur → « Formules de section » → constructeur, la section est la même (n, éléments, positions)`,
            ['n', 'k1', 'p1', 'k2', 'b2', 'h2', 'y2', 'z2', 'sel'].every((k) => avant[k] === apres[k]) && /5\s?502,47/.test(await g.locator('.bib-val').textContent()),
            JSON.stringify({ avant, apres }));
        }
      }
      if (nomF === 'pc') {
        // AU CLAVIER : Tab jusqu'à un choix, Entrée ; Maj+Tab, Espace ; « Ouvrir ce cas dans le calculateur » par Entrée — la
        // fiche change et le focus reste sur le choix, puis sur l'onglet de la vue ouverte (il tombait sur la page, 01/12/2026)
        await g.goto(`${BASE}/bibliotheque-autres?rubrique=poutres`);
        await attendreAutres(g);
        await g.locator('.bib-barre .rdm-vues button[data-valeur="formulaire"]').focus();
        let tabs = 0, vise = '';
        while (tabs < 30 && !/^Répartie/.test(vise)) {
          await g.keyboard.press('Tab');
          tabs++;
          vise = await g.evaluate(() => (document.activeElement.innerText || '').replace(/\s+/g, ' ').trim());
        }
        const foyer = () => g.evaluate(() => ({ titre: (document.querySelector('.fo-fiche h2') || {}).textContent || '', vue: (document.querySelector('.rdm-vues button.on') || {}).dataset?.valeur,
          foyer: document.activeElement === document.body ? 'la page' : `${document.activeElement.className} « ${(document.activeElement.innerText || '').replace(/\s+/g, ' ').trim().slice(0, 30)} »` }));
        await g.keyboard.press('Enter');
        await calmeAutres(g);
        const k1 = await foyer();
        await g.keyboard.press('Shift+Tab');
        await g.keyboard.press('Space');
        await calmeAutres(g);
        const k2 = await foyer();
        // (sans attente : si le focus s'est perdu, Espace a pu ouvrir autre chose — le contrôle rougit, il ne s'arrête pas)
        const calc = await g.evaluate(() => { const e = document.querySelector('.fo-fiche .fo-calc'); if (e) e.focus(); return !!e; });
        if (calc) { await g.keyboard.press('Enter'); await calmeAutres(g); }
        const k3 = await foyer();
        verif(`bibliothèque autres pc · au clavier : ${tabs} Tab jusqu'à « Répartie », Entrée → « ${k1.titre} », le focus reste sur le choix ; Maj+Tab, Espace → « ${k2.titre} » ; « Ouvrir ce cas dans le calculateur » par Entrée → Calculer, le focus sur son onglet (${k3.foyer})`,
          /^Répartie/.test(vise) && k1.titre === 'Deux appuis · charge répartie' && /fo-o on/.test(k1.foyer) && /Répartie/.test(k1.foyer)
          && k2.titre === 'Deux appuis · charge ponctuelle' && /fo-o on/.test(k2.foyer) && /Ponctuelle/.test(k2.foyer)
          && k3.vue === 'calculer' && /Calculer/.test(k3.foyer), JSON.stringify({ vise, k1, k2, k3 }));
      }
      // ---- les contrôles de la demande du 01/12/2026, AUX QUATRE FORMATS
      // une fiche par son LIEN DIRECT (l'adresse d'une fiche, sans saisie)
      await g.goto(`${BASE}/bibliotheque-autres?rubrique=poutres&fiche=continue_4_q`);
      await attendreAutres(g);
      let f = await mesureFiche(g, w);
      verif(`bibliothèque autres ${nomF} · lien direct : la fiche « 5 appuis / 4 travées » s'ouvre, et son exemple 4 × 6 m sous 10 kN/m dit 23,57 / 68,57 / 55,71 kN`,
        f.onglet === 'formulaire' && /5 appuis \/ 4 travées/.test(f.titre) && ['23,57', '68,57', '55,71', '−3/28', '11/28'].every((x) => f.texte.includes(x)),
        JSON.stringify({ titre: f.titre, onglet: f.onglet }));
      if (nomF === 'pc') verif(`bibliothèque autres pc · lien direct : la première formule de la fiche continue (« ${f.premiere ? f.premiere.texte : '—'} ») se voit sans défiler, à ${f.premiere ? f.premiere.haut : '?'} px`,
        premiereVue(f), JSON.stringify(f.premiere));
      await g.screenshot({ path: path.join(OUT, `site_bib_autres_fiche_continue4_${nomF}.png`) });
      if (nomF === 'pc') {
        // « Lien direct » : le bouton copie l'adresse ABSOLUE de la fiche — la racine du site, où sont les pages (le script
        // est dans js/ : une adresse résolue contre lui seul donnerait …/js/bibliotheque-autres)
        await c.grantPermissions(['clipboard-read', 'clipboard-write'], { origin: BASE });
        await g.locator('.fo-act [data-copier]').click();
        await g.waitForTimeout(300);
        const copie = await g.evaluate(async () => ({ lien: await navigator.clipboard.readText().catch((e) => `(${e.message})`),
          toast: ((t) => (t && !t.hidden ? t.textContent.trim() : ''))(document.getElementById('toast')) }));
        verif(`bibliothèque autres pc · « Lien direct » copie l'adresse de la fiche (${copie.lien}) et le dit (« ${copie.toast} »)`,
          copie.lien === `${BASE}/bibliotheque-autres?rubrique=poutres&fiche=continue_4_q` && /copié/.test(copie.toast), JSON.stringify(copie));
      }
      // « Ouvrir ce cas dans le calculateur » : appuis, travées, charge — le calculateur redonne les réactions de la fiche
      await g.locator('.fo-fiche .fo-calc').click();
      await calmeAutres(g);
      let q = await adresse(g);
      const reac = async () => (await g.locator('#bib-tableau .rdm-res tr', { hasText: 'réactions' }).first().textContent()).replace(/\s+/g, ' ');
      let rr = await reac();
      verif(`bibliothèque autres ${nomF} · « Ouvrir ce cas dans le calculateur » : Calculer s'ouvre sur 5 appuis / 4 travées de 6 m sous 10 kN/m, et ses réactions sont celles de la fiche`,
        q.vue === 'calculer' && q.modele === 'continue' && q.nt === '4' && q.n === '1' && q.t1 === 'q' && ['23,57', '68,57', '55,71'].every((x) => rr.includes(x)),
        JSON.stringify({ q, rr }));
      // la saisie GARDÉE : changer la charge, passer à la fiche, revenir
      await g.locator('#bib-tableau .rdm-charges input[data-param="v1"]').fill('12');
      await g.keyboard.press('Tab');
      await calmeAutres(g);
      await cliquerVue(g, 'formulaire');
      q = await adresse(g);
      const titreRetour = (await mesureFiche(g, w)).titre;
      await cliquerVue(g, 'calculer');
      const q2 = await adresse(g);
      rr = await reac();
      verif(`bibliothèque autres ${nomF} · saisie gardée : q = 12 kN/m saisi, puis la fiche (la même : ${titreRetour.slice(0, 30)}…), puis Calculer — la charge est toujours 12 kN/m, dans le champ et dans les réactions (R_A = 28,29 kN)`,
        q.vue === 'formulaire' && q.v1 === '12' && /5 appuis/.test(titreRetour) && q2.vue === 'calculer' && q2.v1 === '12'
        && (await g.locator('#bib-tableau .rdm-charges input[data-param="v1"]').inputValue()) === '12' && rr.includes('28,29'), JSON.stringify({ q, q2, rr }));
      // une ANCIENNE adresse de calcul (sans « vue ») ouvre Calculer
      await g.goto(`${BASE}/bibliotheque-autres?rubrique=poutres&modele=continue&nt=2`);
      await attendreAutres(g);
      q = await adresse(g);
      verif(`bibliothèque autres ${nomF} · une ancienne adresse de calcul (?rubrique=poutres&modele=continue&nt=2) ouvre Calculer : l'onglet allumé, les résultats, M_B = −45,00 kN·m dans la bande`,
        q.vue === 'calculer' && (await g.locator('.bib-barre .rdm-vues button.on').getAttribute('data-valeur')) === 'calculer'
        && await g.locator('#bib-tableau .rdm-res').isVisible() && /−45,00/.test(await g.locator('.bib-val').textContent()), JSON.stringify(q));
      // l'IMPRESSION d'une fiche, sans rien saisir (une page neuve : l'adresse de la fiche seule)
      await g.goto(`${BASE}/bibliotheque-autres?rubrique=poutres&fiche=appuis_P`);
      await attendreAutres(g);
      await g.emulateMedia({ media: 'print' });
      const imp = await g.evaluate(() => {
        const d = (s) => { const e = document.querySelector(s); return e ? getComputedStyle(e).display : 'absent'; };
        const vis = (e) => !!e && e.checkVisibility({ visibilityProperty: true, opacityProperty: true });
        return { menu: d('.bib-menu'), barre: d('.bib-barre'), choix: d('.fo-choix'), actions: d('.fo-act'), entete: d('.rdm-imp'),
          premier: document.querySelector('.rdm').firstElementChild.className, fiche: vis(document.querySelector('.fo-fiche')),
          formules: [...document.querySelectorAll('.fo-f')].filter(vis).length, lignes: [...document.querySelectorAll('.fo-fiche .rdm-fc tr')].filter(vis).length,
          texte: document.querySelector('.fo-fiche').textContent.replace(/\s+/g, ' '),
          // le bloc replié à l'écran (domaine, convention, légende) s'imprime en entier
          repli: vis(document.querySelector('.fo-fiche .fo-repli-c')), repliFerme: !!document.querySelector('.fo-fiche .fo-repli-c[hidden]'),
          legende: [...document.querySelectorAll('.fo-fiche .fo-repli-c .fo-leg tr')].filter(vis).length };
      });
      await g.screenshot({ path: path.join(OUT, `site_bib_autres_fiche_impression_${nomF}.png`), fullPage: true });
      await g.emulateMedia({ media: 'screen' });
      verif(`bibliothèque autres ${nomF} · impression d'une fiche sans saisie : le menu, la barre, le choix et les boutons disparaissent ; l'en-tête EN TÊTE ; la fiche, ses ${imp.formules} formules (P·L/4…) et son exemple (${imp.lignes} lignes) restent`,
        imp.menu === 'none' && imp.barre === 'none' && imp.choix === 'none' && imp.actions === 'none' && imp.entete !== 'none' && /rdm-imp/.test(imp.premier)
        && imp.fiche && imp.formules >= 15 && imp.lignes >= 5 && /P·L\/4/.test(imp.texte) && /Lien direct/.test(imp.texte), JSON.stringify({ ...imp, texte: undefined }));
      verif(`bibliothèque autres ${nomF} · impression d'une fiche : le domaine, la convention et la légende, repliés à l'écran, s'impriment en entier (${imp.legende} lignes de légende)`,
        imp.repliFerme && imp.repli && imp.legende >= 4 && /Domaine de validité/.test(imp.texte) && /Convention de signes/.test(imp.texte), JSON.stringify({ repli: imp.repli, ferme: imp.repliFerme, legende: imp.legende }));
      // la SÉLECTION d'une pièce par le dessin (Sections) : elle est choisie, seul son panneau est déplié, et il se voit
      await g.goto(`${BASE}/bibliotheque-autres?rubrique=sections&vue=calculer`);
      await attendreAutres(g);
      const piece = g.locator('.rdm-svg g.elt[data-element="2"] > path');
      const bp = await piece.boundingBox();
      if (doigt) await g.touchscreen.tap(bp.x + bp.width * 0.8, bp.y + bp.height / 2); else await g.mouse.click(bp.x + bp.width * 0.8, bp.y + bp.height / 2);
      await calmeAutres(g);
      await g.waitForTimeout(250);
      const choisi = await g.evaluate((haut) => {
        const vis = (e) => !!e && e.checkVisibility({ visibilityProperty: true, opacityProperty: true });
        const on = document.querySelector('#bib-tableau .rdm-el.on');
        const r = on ? on.getBoundingClientRect() : null;
        // à l'écran : le panneau entier au-dessus de la barre du bas (80 px), ou, s'il est plus haut que l'écran, son haut près
        // du haut — sans le défilement de data-voir, au téléphone, il commençait à 597 px et finissait sous la barre (mesuré)
        return { sel: new URLSearchParams(location.search).get('sel'), element: on ? on.dataset.element : null, ouverts: document.querySelectorAll('#bib-tableau .rdm-el-f').length,
          panneau: vis(on && on.querySelector('.rdm-el-f')), titre: on ? (on.querySelector('.rdm-el-h') || {}).textContent : '', haut: r ? Math.round(r.top) : null,
          bas: r ? Math.round(r.bottom) : null, dansEcran: !!r && r.top >= 0 && (r.bottom <= haut - 80 || r.top <= 140),
          // la barre du bas (téléphone) : là où l'œil la voit — elle passait SUR le panneau, à 453 px (01/12/2026)
          nav: vis(document.querySelector('.mnav')) ? [Math.round(document.querySelector('.mnav').getBoundingClientRect().top), Math.round(document.querySelector('.mnav').getBoundingClientRect().bottom)] : null,
          defile: Math.round(scrollY) };
      }, h);
      verif(`bibliothèque autres ${nomF} · sections : ${doigt ? 'toucher' : 'cliquer'} la pièce 2 sur le dessin la choisit ; seul SON panneau est déplié (« ${(choisi.titre || '').trim()} ») et il est à l'écran`,
        choisi.sel === '2' && choisi.element === '2' && choisi.ouverts === 1 && choisi.panneau && /Modifier l'élément choisi · n° 2/.test(choisi.titre || '') && choisi.dansEcran,
        JSON.stringify(choisi));
      if (choisi.nav) verif(`bibliothèque autres ${nomF} · sections : la page descendue de ${choisi.defile} px vers le panneau, la barre du bas reste au bas de l'écran (${choisi.nav.join('–')} px pour ${h}) et ne le couvre pas`,
        Math.abs(choisi.nav[1] - h) <= 1, JSON.stringify(choisi.nav));
      await g.screenshot({ path: path.join(OUT, `site_bib_autres_sections_piece_${nomF}.png`) });
      if (nomF === 'pc') {
        await g.goto(`${BASE}/bibliotheque-autres?rubrique=sections&vue=calculer`);
        await attendreAutres(g);
        // ---- sections : glisser l'élément 2 (le plat posé sur le HEA 200), un clic choisit, ajouter, retirer, un exemple
        const pasEcran = (sel) => g.evaluate((sel) => JSON.parse(document.querySelector(sel).dataset.glisser).ech * document.querySelector('.rdm-svg').getScreenCTM().a, sel);
        let bb = await g.locator('.rdm-svg g.elt[data-element="2"] > path').boundingBox();
        let ech = await pasEcran('.rdm-svg g.elt[data-element="2"]');
        await g.mouse.move(bb.x + bb.width / 2 + 40, bb.y + bb.height / 2);
        await g.mouse.down();
        await g.mouse.move(bb.x + bb.width / 2 + 40 + 30 * ech, bb.y + bb.height / 2 - 20 * ech, { steps: 8 });
        const pendant = await g.evaluate(() => ({ t: (document.querySelector('.rdm-svg text.glis-t') || {}).textContent || '',
          suit: document.querySelector('.rdm-svg g.elt[data-element="2"]').classList.contains('glisse') }));
        await g.mouse.up();
        await calmeAutres(g);
        let q = await adresse(g);
        verif('bibliothèque autres pc · sections : glisser le plat de (+30 ; +20) mm → y2 = 30, z2 = 121, il devient l\'élément choisi ; pendant le geste il suit et une étiquette dit sa position',
          q.y2 === '30' && q.z2 === '121' && q.sel === '2' && pendant.suit && /30/.test(pendant.t) && /121/.test(pendant.t), JSON.stringify({ q, pendant }));
        bb = await g.locator('.rdm-svg g.elt[data-element="1"] > path').boundingBox();
        await g.mouse.click(bb.x + bb.width / 2, bb.y + bb.height - 6);
        await calmeAutres(g);
        q = await adresse(g);
        verif('bibliothèque autres pc · sections : un clic choisit le profilé sans le déplacer', q.sel === '1' && (q.y1 || '0') === '0' && (q.z1 || '0') === '0', JSON.stringify(q));
        await g.locator('.rdm-elements .rdm-plus button', { hasText: 'Plat' }).first().click();
        await calmeAutres(g);
        q = await adresse(g);
        const pose = q.n === '3' && q.sel === '3';
        await g.locator('.rdm-el.on button[aria-label^="Retirer"]').click();
        await calmeAutres(g);
        q = await adresse(g);
        verif('bibliothèque autres pc · sections : « + Plat » ajoute un troisième élément, choisi ; « Retirer » le retire et l\'adresse n\'en garde rien',
          pose && q.n === '2' && !Object.keys(q).some((k) => /^[a-z]+3(_\d+)?$/.test(k)), JSON.stringify(q));
        await g.locator('.rdm-ex button', { hasText: 'Demi-HEA' }).click();
        await calmeAutres(g);
        q = await adresse(g);
        verif('bibliothèque autres pc · sections : l\'exemple « Demi-HEA » remplace la section (un HEA 300 coupé à mi-hauteur, seul)', q.n === '1' && q.p1 === 'HEA 300' && q.c1 === 'haut' && !('k2' in q), JSON.stringify(q));
        await g.locator('.rdm-el-f input[data-param="y1"]').fill('25');
        await g.keyboard.press('Tab');
        await calmeAutres(g);
        const foyer = await g.evaluate(() => document.activeElement && document.activeElement.dataset.param);
        verif('bibliothèque autres pc · sections : saisir y1 = 25 puis Tab → la valeur est prise et le champ suivant (z1) garde le foyer', (await adresse(g)).y1 === '25' && foyer === 'z1', String(foyer));
        // ---- poutres : glisser la charge ponctuelle, la borne, la ligne « flèche »
        await g.goto(`${BASE}/bibliotheque-autres?rubrique=poutres&n=2&t2=P&a2=2`);
        await attendreAutres(g);
        bb = await g.locator('.rdm-svg g.charge[data-charge="2"] rect.prise').boundingBox();
        ech = await pasEcran('.rdm-svg g.charge[data-charge="2"]');
        await g.mouse.move(bb.x + bb.width / 2, bb.y + bb.height / 2);
        await g.mouse.down();
        await g.mouse.move(bb.x + bb.width / 2 + 1.5 * ech, bb.y + bb.height / 2 + 4, { steps: 8 });
        await g.mouse.up();
        await calmeAutres(g);
        const a1 = (await adresse(g)).a2;
        bb = await g.locator('.rdm-svg g.charge[data-charge="2"] rect.prise').boundingBox();
        await g.mouse.move(bb.x + bb.width / 2, bb.y + bb.height / 2);
        await g.mouse.down();
        await g.mouse.move(bb.x + bb.width / 2 + 9 * ech, bb.y + bb.height / 2, { steps: 8 });
        await g.mouse.up();
        await calmeAutres(g);
        verif('bibliothèque autres pc · poutres : glisser la charge ponctuelle de +1,5 m → a2 = 3,5 ; au-delà de l\'appui elle s\'arrête au bout de la poutre (a2 = 6)',
          a1 === '3.5' && (await adresse(g)).a2 === '6', JSON.stringify({ a1, a2: (await adresse(g)).a2 }));
        await g.locator('.rdm-res tr[data-sel]', { hasText: 'flèche' }).click();
        await calmeAutres(g);
        verif('bibliothèque autres pc · poutres : un clic sur la ligne « flèche » la met dans la bande (mm) et dans l\'adresse (g=f)',
          /mm/.test(await g.locator('.bib-val').textContent()) && (await adresse(g)).g === 'f', await g.locator('.bib-val').textContent());
        // ---- plaques : un clic sur un bord, un cas REFUSÉ (sans valeur), un préréglage — dans Calculer (le harnais SUIT : sans
        // donnée de calcul, la rubrique s'ouvre sur le Formulaire depuis le 01/12/2026)
        await g.goto(`${BASE}/bibliotheque-autres?rubrique=plaques&vue=calculer`);
        await attendreAutres(g);
        await g.locator('.rdm-svg g.bord[data-bord="y0"] rect.b-zone').click({ position: { x: 60, y: 8 } });
        await calmeAutres(g);
        const b1 = (await adresse(g)).by0;
        await g.locator('.rdm-svg g.bord[data-bord="y0"] rect.b-zone').click({ position: { x: 60, y: 8 } });
        await calmeAutres(g);
        await g.locator('.rdm-svg g.bord[data-bord="x0"] rect.b-zone').click({ position: { x: 8, y: 60 } });
        await calmeAutres(g);
        q = await adresse(g);
        const refus = { n: await g.locator('.rdm-refus').count(), vu: await g.locator('.rdm-refus').first().isVisible().catch(() => false), v: (await g.locator('.bib-val').textContent()).trim() };
        verif('bibliothèque autres pc · plaques : un clic sur le bord bas le fait encastré, un second libre ; bas libre + gauche encastré est REFUSÉ à l\'écran, dit, sans aucune valeur (la bande montre « — »)',
          b1 === 'E' && q.by0 === 'L' && q.bx0 === 'E' && refus.n === 1 && refus.vu && refus.v.startsWith('—') && !/\d/.test(refus.v), JSON.stringify({ b1, q, refus }));
        await g.screenshot({ path: path.join(OUT, 'site_bib_autres_plaques_refus_pc.png') });
        await g.locator('.rdm-bords-b .rdm-plus button', { hasText: '4 encastrés' }).click();
        await calmeAutres(g);
        verif('bibliothèque autres pc · plaques : le préréglage « 4 encastrés » rétablit un cas calculé', (await g.locator('.rdm-refus').count()) === 0 && (await adresse(g)).byb === 'E' && /\d/.test(await g.locator('.bib-val').textContent()));
        // ---- l'impression : la feuille seule
        await g.emulateMedia({ media: 'print' });
        const imp = await g.evaluate(() => { const d = (s) => { const e = document.querySelector(s); return e ? getComputedStyle(e).display : 'absent'; };
          return { menu: d('.bib-menu'), barre: d('.bib-barre'), entete: d('.rdm-imp'), feuille: document.querySelectorAll('.rdm-fc tr').length, premier: document.querySelector('.rdm').firstElementChild.className }; });
        await g.emulateMedia({ media: 'screen' });
        verif('bibliothèque autres pc · impression : le menu et la barre disparaissent, l\'en-tête de la feuille apparaît EN TÊTE, la feuille de calcul reste',
          imp.menu === 'none' && imp.barre === 'none' && imp.entete !== 'none' && imp.entete !== 'absent' && /rdm-imp/.test(imp.premier) && imp.feuille >= 8, JSON.stringify(imp));
      }
      verif(`bibliothèque autres ${nomF} : aucune erreur JavaScript`, !g.erreurs.length, g.erreurs.join(' | ').slice(0, 300));
      await c.close();
    }
  }

  // ---------------------------------------------------------------- la NOTE PDF de chaque module qui la fait (filtre « note_pdf »)
  // Décision de l'ingénieur du 09/11/2026 : les notes PDF de Streamlit passent sur le site (docs/site/MODULES_SITE.md
  // § 4 quinquies). Les modules sont ceux dont la page le DIT (body data-note-pdf="1", écrit par construire.NOTE_PDF :
  // une source) ; chacun s'ouvre sur sa note « riche » (construire.NOTES_RELEVE, la même que le relevé du paquet de la
  // note : plusieurs éléments), semée dans ce navigateur. Au PC (1440), à la tablette (1024) et au téléphone (iPhone 13) :
  // le bouton « Note PDF » est VISIBLE et actif (mesuré), le clic → le moteur du navigateur → un téléchargement
  // (événement download) ; le fichier est un PDF (%PDF-), ses pages (pdfinfo), et son texte (pdftotext) porte le NOM de
  // chaque élément, le taux de chaque élément que la liste de l'écran affiche, et les chiffres clés que le cadre Résultat
  // MONTRE (parité écran ↔ PDF dans le vrai navigateur) ; le message « … téléchargé » se voit ; aucune erreur JavaScript.
  // Le temps de préparation (du clic au téléchargement) est dit.
  //   filtre « note_pdf » : tous les modules qui font leur note ; « note_pdf:dalle » : celui-là (le harnais d'un module,
  //   outils/parcours_parallele.py --module, 28/11/2026)
  if (!FILTRE || FILTRE === 'note_pdf' || FILTRE.startsWith('note_pdf:')) {
    const fs = require('fs');
    const cp = require('child_process');
    await p.goto(`${BASE}/`);
    const MODS = await p.evaluate(async () => (await import('./js/modules.js')).MODULES);
    // les modules qui font leur note : ce que leur page dit (construire.NOTE_PDF)
    const avec = [];
    for (const k of Object.keys(MODS)) {
      const html = await (await p.request.get(`${BASE}/${MODS[k].page}`)).text();
      if (/<body[^>]*data-note-pdf="1"/.test(html)) avec.push(k);
    }
    // les notes riches : le code de construire.NOTES_RELEVE, joué par le moteur du dépôt (les mêmes saisies que l'écran)
    const PY = process.env.PYTHON || (fs.existsSync('/usr/bin/python3.12') ? '/usr/bin/python3.12' : 'python3');
    const ETATS = [
      'import json, sys',
      'sys.path.insert(0, sys.argv[1] + "/site/web")',
      'import construire as K',
      'out, car = {}, {}',
      'for k in K.NOTE_PDF:',
      '    ns = {}',
      '    exec(K.NOTES_RELEVE[k], ns)',
      '    out[k] = ns["etat"]',
      '    if isinstance(ns.get("carnet"), list):',
      '        car[k] = ns["carnet"]',
      'print(json.dumps({"note_pdf": list(K.NOTE_PDF), "etats": out, "carnets": car}))',
    ].join('\n');
    const fe = cp.spawnSync(PY, ['-c', ETATS, path.join(__dirname, '..', '..')], { encoding: 'utf8', cwd: path.join(__dirname, '..', '..'), maxBuffer: 1 << 26 });
    let riches = null;
    try { riches = JSON.parse(fe.stdout.trim().split('\n').pop()); } catch (e) { /* le contrôle rougit */ }
    verif(`note PDF : les pages qui le disent sont celles de construire.NOTE_PDF (${avec.join(', ')}), chacune a sa note riche`,
      riches && avec.length >= 1 && JSON.stringify([...avec].sort()) === JSON.stringify([...riches.note_pdf].sort())
      && avec.every((k) => riches.etats[k]), String(fe.stderr || '').slice(-300) || JSON.stringify(riches && riches.note_pdf));
    // (« note_pdf:<clé> » : ce module seul — il doit être de ceux qui font leur note, sinon le filtre ne jouerait rien)
    const notesJouees = FILTRE.startsWith('note_pdf:') ? avec.filter((k) => k === FILTRE.slice(9)) : avec;
    if (FILTRE.startsWith('note_pdf:')) verif(`note PDF : ${FILTRE.slice(9)} fait sa note (sa page le dit)`, notesJouees.length === 1, avec.join(', '));
    const norm = (t) => String(t || '').replace(/[   ]/g, ' ').replace(/\s+/g, ' ').replace(/(\d) (?=\d)/g, '$1');
    // les chiffres clés que le cadre Résultat MONTRE : la hauteur minimale et les sections d'acier (béton armé, établi
    // compact), sinon le taux de tête (η)
    // (le chiffre lu, et la forme sous laquelle la note l'écrit : « 58,5 cm », « = 1194 mm 2 », « 804 mm² », « 14 % »).
    // Le chip du verdict arrondit η à l'unité (commun.pct) ; une note qui imprime η à la décimale (les cornières :
    // « η max 95,8 % ») le porte à la précision du chip — son η max est à moins d'une unité du chip (10/11/2026)
    const CHIFFRES = [
      // (DAL8, 13/11/2026 : la dalle détaille « hmin = 12,6 + 3,5 = 16,1 cm » — on lit la somme, le dernier membre)
      ['h min', /hmin\s*=\s*(?:[\d,]+\s*\+\s*[\d,]+\s*=\s*)?(\d+(?:,\d+)?)\s*cm/, (v) => `${v} cm`], ['A s,requis', /As,requis\s*=\s*(\d+)/, (v) => `= ${v} mm`],
      ['A s,posé', /As,posé\s*=\s*(\d+)\s*mm²/, (v) => `${v} mm²`], ['A s,néc', /As,néc\s*=\s*(\d+)/, (v) => `= ${v} mm`],
      // (03/12/2026) η lu À LA DÉCIMALE quand la pastille l'écrit ainsi : les soudures écrivent leur taux par une règle unique
      // (acier/soudures/affichage.taux_texte : « 60,7 % », « 100,04 % ») — la note imprime le même texte
      ['A s', /As\s*=\s*(\d+)\s*mm²/, (v) => `${v} mm²`], ['η', /η\s*(\d+(?:,\d+)?)\s*%/, (v) => `${v} %`],
      // (les barres en acier : le taux de chaque MÉTHODE se lit sur sa carte — ``tauxCartes``, plus bas ; la note écrit le même
      // taux sous le nom de la barre : « 88 % ELS · 58 % Eurocode 3 »)
      // (le Générateur SAF, 14/11/2026 : la contrainte de contact — « σ 1,12 kg/cm² » dans la pastille, « 110,2 kPa » dans la
      // comparaison ; la note écrit « σ max = 110,2 kPa (1,12 kg/cm²) »)
      ['σ (kPa)', /Contrainte de contact\s*(\d+,\d)\s*kPa/, (v) => `${v} kPa`],
      ['σ (kg/cm²)', /σ\s*(\d+,\d+)\s*kg\/cm²/, (v) => `${v} kg/cm²`],
      // (le Générateur SAF, lot 4 : les cartes du module poutre — « σ max = 0,59 kg/cm² » dans la carte SOL, « h_min = 38,8 ≤ h »
      // et « A_s,néc = 1280 ≤ … » dans les cartes des bandes ; la note les écrit sous la même forme)
      ['σ max', /σ max\s*=\s*(\d+,\d+)\s*kg\/cm²/, (v) => `σ max = ${v} kg/cm²`],
      ['h_min', /h_min\s*=\s*(\d+,\d+)\s*≤/, (v) => `h_min = ${v} ≤`],
      ['A_s,néc', /A_s,néc\s*=\s*(\d+)\s*≤/, (v) => `A_s,néc = ${v} ≤`],
      // (intégration du lot C) le Prix des grues : le total de la grue — « 360 € HTVA » à l'écran, « Total HTVA 360 € » dans le rapport
      ['total HTVA', /(\d+)\s*€\s*HTVA/, (v) => `${v} €`],
    ];
    // (26/11/2026 — le harnais SUIT la mise à jour 1 des barres, § 1.4 : les grosses pastilles « N % Méthode ELS (NBN B 51-001)
    //  · … » et « N % Eurocode 3 · … » sont retirées du résultat depuis fc078b7, et ce filtre les lisait encore — 6 rouges
    //  hérités, identiques sur la version en ligne.) Le taux d'une méthode se lit sur SA carte : le PLUS FORT de ses lignes —
    //  celui que la note écrit sous le nom de la barre (« 113 % ELS » pour une carte qui montre 111 % au déversement et 113 %
    //  à la contrainte équivalente) ; une méthode que l'option n'affiche pas n'a pas de carte : pas de taux.
    const tauxCartes = (pg) => pg.$$eval('#resultat .et-bloc[data-theme]', (bs, VIS) => {
      const out = {};
      for (const b of bs) {
        if (!b.checkVisibility(VIS)) continue;
        const n = ((b.querySelector('.et-bloc-t .n') || {}).textContent || '').trim();
        const cle = n === 'ELS' ? 'els' : n === 'Eurocode 3' ? 'ec3' : null;
        if (!cle) continue;
        const taux = [...b.querySelectorAll('.el.vc .pct')].map((c) => parseFloat(c.textContent.replace(/[^\d,]/g, '').replace(',', '.'))).filter((x) => Number.isFinite(x));
        out[cle] = taux.length ? Math.round(Math.max(...taux)) : null;
      }
      return out;
    }, { visibilityProperty: true, opacityProperty: true });
    // (intégration du lot C, le harnais suit) la « Note PDF » du Prix des grues est le RAPPORT DE LA GRUE OUVERTE
    // (api_web/prix_grues.py, prix_grues_rapport.py : « Prix grue <repère> - <note>.pdf », une page par grue) et non la note de
    // tous les éléments : le nom du fichier, le nombre de pages et les noms se lisent pour la grue ouverte — et elle seule
    const RAPPORT_GRUE = new Set(['prix_grues']);
    const FORMATS_NOTE = [
      ['pc', { viewport: { width: 1440, height: 900 }, deviceScaleFactor: 1 }],
      ['tablette', { viewport: { width: 1024, height: 768 }, deviceScaleFactor: 1, hasTouch: true }],
      ['telephone', { ...devices['iPhone 13'] }],
    ];
    const temps = [];
    for (const [fmt, opts] of FORMATS_NOTE) {
      const c = await b.newContext({ ...opts, acceptDownloads: true, locale: 'fr-BE' });
      const g = await c.newPage();
      g.erreurs = [];
      g.on('pageerror', (e) => g.erreurs.push(e.message));
      g.on('console', (m) => { if (m.type() === 'error') g.erreurs.push(m.text().slice(0, 300)); });
      await ouvrir(g, `${BASE}/`);
      const tel = fmt === 'telephone';
      for (const k of notesJouees) {
        if (!riches || !riches.etats[k]) continue;
        const id = `note-pdf-${k}`;
        // (intégration du lot C, le harnais suit) un module à CARNET (le Prix des grues : sa base des prix) reçoit celui de sa
        // recette (construire.NOTES_RELEVE : la mini-base fictive du relevé), comme l'import l'écrit (js/carnet.js) : sans
        // lui, la note riche ne se calculait pas dans un navigateur neuf (12 rouges hérités, identiques sur 766659c)
        await g.evaluate(([id, k, etat, carnet]) => {
          let notes = {};
          try { notes = JSON.parse(localStorage.getItem('stab.notes.v1') || '{}') || {}; } catch (e) { notes = {}; }
          notes[id] = { id, module: k, nom: 'Contrôle note PDF', chantier: 'Essai nuit', dossier: '', indice: 'B', cree: Date.now(), modifie: Date.now(),
                        etat, resume: null, vignette: '' };
          localStorage.setItem('stab.notes.v1', JSON.stringify(notes));
          if (Array.isArray(carnet)) {
            let c = null;
            try { c = JSON.parse(localStorage.getItem('stab.carnets.v1') || 'null'); } catch (e) { c = null; }
            if (!c || typeof c !== 'object' || !c.modules || typeof c.modules !== 'object') c = { modules: {} };
            c.modules[k] = carnet;
            localStorage.setItem('stab.carnets.v1', JSON.stringify(c));
          }
        }, [id, k, riches.etats[k], (riches.carnets || {})[k] || null]);
        await pretEcran(g, { apres: await ouvrir(g, `${BASE}/${MODS[k].page}?note=${id}`) });
        await g.waitForFunction(() => { const r = document.getElementById('resultat'); return r && !r.querySelector('.attente') && r.textContent.trim().length > 20; }, null, { timeout: 60000 }).catch(() => {});
        if (tel) { await g.click('.mtabs [data-onglet="resultat"]'); await g.waitForTimeout(300); }
        // ce que l'écran montre : les noms des éléments (la liste de l'établi compact, ou celle « Dans cette note »), le taux
        // de chaque élément de la liste, et le texte VISIBLE du cadre Résultat
        const ecran = await g.evaluate(() => {
          const premier = (e) => [...e.childNodes].filter((n) => n.nodeType === 3).map((n) => n.textContent).join('').trim();
          const noms = [...document.querySelectorAll('.et-elt-liste .et-elt-i .nom')].map((e) => e.textContent.trim())
            .concat([...document.querySelectorAll('#donnees .elements .ni .t')].map((e) => (e.querySelector('.nom') ? e.querySelector('.nom').textContent.trim() : premier(e))));
          const pcts = [...document.querySelectorAll('#donnees .elements .ni .pct')].map((e) => e.textContent.trim());
          const r = document.getElementById('resultat');
          const vu = r.checkVisibility({ visibilityProperty: true, opacityProperty: true });
          return { noms, pcts, texte: vu ? r.innerText : '', vu };
        });
        const tEcran = norm(ecran.texte);
        const chiffres = [];
        for (const [nom, re, forme] of CHIFFRES) { const m = tEcran.match(re); if (m) chiffres.push([nom, forme(m[1])]); }
        // (26/11/2026 — le harnais SUIT la revue de l'écran des assemblages : plus de gros « η N % » en tête du résultat ; le
        //  taux de l'assemblage ouvert se lit dans l'en-tête du bloc « Vérifications » — « À vérifier · 56 % » —, et la note
        //  l'écrit « η max 56,3 % » : comparé comme le « η » d'avant, à l'arrondi près)
        if (k === 'assemblages') { const m = tEcran.match(/VÉRIFICATIONS (?:Conforme, attention|Conforme|Non conforme|À vérifier) · (\d+)\s*%/i); if (m) chiffres.push(['η', `${m[1]} %`]); }
        // (lot C, intégration vague 2) les barres : la note imprime les méthodes de son option (C5 ; la note semée est « ec3 » :
        // son dernier geste, « methodes », règle l'option de TOUTE la note depuis C0) — une méthode non imprimée n'a pas de taux
        // à comparer ; « η » est la pastille de la première méthode, déjà comparée par son nom. Le taux ELS de la note est le
        // plus fort de la méthode (contrôle hérité compris) : à l'écran, la pastille du verdict, ou le « (contrôle hérité) : N % »
        // écrit dessous quand il la dépasse (C4) — le plus grand des deux.
        if (k === 'profil') {
          const imp = (riches.etats[k] || {}).impression || 'deux';
          const herite = tEcran.match(/\(contrôle hérité\) : (\d+)\s*%/);
          const tc = await tauxCartes(g);
          if (tc.els !== null && tc.els !== undefined) chiffres.push(['taux ELS', `${tc.els} % ELS`]);
          if (tc.ec3 !== null && tc.ec3 !== undefined) chiffres.push(['taux Eurocode 3', `${tc.ec3} % Eurocode 3`]);
          for (let i = chiffres.length - 1; i >= 0; i--) {
            const [nom, v] = chiffres[i];
            if (nom === 'η' || (nom === 'taux ELS' && imp === 'ec3') || (nom === 'taux Eurocode 3' && imp === 'historique')) chiffres.splice(i, 1);
            else if (nom === 'taux ELS' && herite && +herite[1] > parseInt(v, 10)) chiffres[i] = [nom, `${herite[1]} % ELS`];
          }
        }
        // le bouton : là où l'œil le trouve — la barre du haut (PC, tablette), la barre du bas (téléphone) ; et au
        // téléphone, l'entrée du menu ⋯ est active elle aussi
        const sel = tel ? '.mbar [data-action="pdf"]' : '.top [data-action="pdf"]';
        const bouton = await g.evaluate((s) => {
          const e = [...document.querySelectorAll(s)].find((x) => x.checkVisibility({ visibilityProperty: true, opacityProperty: true }));
          if (!e) return null;
          const r = e.getBoundingClientRect();
          return { l: Math.round(r.width), h: Math.round(r.height), grise: e.disabled || e.getAttribute('aria-disabled') === 'true',
                   dedans: r.left >= 0 && r.right <= innerWidth + 0.5 && r.top >= 0 && r.bottom <= innerHeight + 0.5 };
        }, sel);
        let menu = null;
        if (tel) {
          await g.click('#menu-m');
          await g.waitForTimeout(200);
          menu = await g.evaluate(() => {
            const e = document.querySelector('#mmenu [data-action="pdf"]');
            const r = e && e.getBoundingClientRect();
            return e ? { vu: e.checkVisibility({ visibilityProperty: true, opacityProperty: true }) && r.width > 40 && r.height > 30,
                         grise: e.getAttribute('aria-disabled') === 'true' || /bientôt/.test(e.textContent) } : null;
          });
          await g.keyboard.press('Escape');
          await g.waitForTimeout(150);
        }
        verif(`note PDF · ${k} · ${fmt} : le bouton « Note PDF » est visible, dans l'écran, à sa taille, actif${tel ? ' (barre du bas, et dans le menu ⋯)' : ''}`,
          bouton && bouton.l >= 30 && bouton.h >= 28 && !bouton.grise && bouton.dedans && (!tel || (menu && menu.vu && !menu.grise)),
          JSON.stringify({ bouton, menu }));
        // le téléchargement, ou le refus du moteur (un message rouge) : le premier des deux — un refus n'attend pas trois minutes
        const t0 = Date.now();
        const attendu = g.waitForEvent('download', { timeout: 180000 }).catch(() => null);
        await g.click(sel);
        const refus = g.waitForFunction(() => { const e = document.getElementById('toast'); return e && e.classList.contains('erreur') && e.checkVisibility(); },
          null, { timeout: 180000 }).then(() => 'refus', () => null);
        const premier = await Promise.race([attendu, refus]);
        const dl = premier && premier !== 'refus' ? premier : null;
        const duree = (Date.now() - t0) / 1000;
        temps.push(`${k}·${fmt} ${duree.toFixed(1)} s`);
        const fpdf = path.join(OUT, `site_note_pdf_${k}_${fmt}.pdf`);
        let tete = '', pages = 0, texte = '';
        if (dl) {
          await dl.saveAs(fpdf);
          tete = fs.readFileSync(fpdf).subarray(0, 5).toString();
          const info = cp.spawnSync('pdfinfo', [fpdf], { encoding: 'utf8' }).stdout || '';
          pages = +((info.match(/Pages:\s+(\d+)/) || [])[1] || 0);
          texte = norm(cp.spawnSync('pdftotext', ['-layout', fpdf, '-'], { encoding: 'utf8', maxBuffer: 1 << 26 }).stdout);
        }
        await g.waitForTimeout(300);
        const t = await g.evaluate(() => { const e = document.getElementById('toast'); return { vu: e.checkVisibility(), texte: e.textContent, erreur: e.classList.contains('erreur') }; });
        const grue = RAPPORT_GRUE.has(k);
        verif(`note PDF · ${k} · ${fmt} : le clic télécharge la note (« ${dl ? dl.suggestedFilename() : '—'} », ${pages} pages, ${duree.toFixed(1)} s), un PDF, et le message le dit`,
          dl && (grue ? /^Prix grue .+ - .+\.pdf$/ : /^Note de calcul - .+\.pdf$/).test(dl.suggestedFilename()) && tete === '%PDF-'
          && pages >= (grue ? 1 : Math.max(2, ecran.noms.length))
          && t.vu && !t.erreur && /téléchargé$/.test(t.texte), JSON.stringify({ nom: dl && dl.suggestedFilename(), tete, pages, toast: t }));
        if (grue) {
          // la grue ouverte (actif de la note semée) est nommée ; les autres ne le sont pas (le rapport est le sien)
          const ouverte = ecran.noms[(riches.etats[k] || {}).actif || 0];
          const autres = ecran.noms.filter((n) => n !== ouverte && texte.includes(norm(n)));
          verif(`note PDF · ${k} · ${fmt} : le rapport nomme la grue ouverte (${ouverte}), et elle seule (la note en a ${ecran.noms.length} : ${ecran.noms.join(' ; ')})`,
            ecran.noms.length >= 2 && !!ouverte && texte.includes(norm(ouverte)) && !autres.length, JSON.stringify({ ouverte, autres, noms: ecran.noms }));
        } else {
          const absents = ecran.noms.filter((n) => !texte.includes(norm(n)));
          verif(`note PDF · ${k} · ${fmt} : le PDF nomme chacun des ${ecran.noms.length} éléments de la note (${ecran.noms.join(' ; ')})`,
            ecran.noms.length >= 2 && ecran.noms.every((n) => n.length > 0) && !absents.length, JSON.stringify({ absents, noms: ecran.noms }));
        }
        const pctAbsents = ecran.pcts.filter((x) => !texte.includes(norm(x)));
        const etaProche = (v) => [...texte.matchAll(/η\s*(?:max\s*)?(\d+(?:,\d+)?)\s*%/g)].some((m) => Math.abs(parseFloat(m[1].replace(',', '.')) - parseInt(v, 10)) < 1);
        const chAbsents = chiffres.filter(([nom, v]) => !texte.includes(v) && !(nom === 'η' && etaProche(v)));
        verif(`note PDF · ${k} · ${fmt} : parité écran ↔ PDF — ${chiffres.map(([n, v]) => `${n} « ${v} »`).join(', ')}${ecran.pcts.length ? ` ; taux de la liste ${ecran.pcts.join(', ')}` : ''}`,
          ecran.vu && chiffres.length >= 1 && !chAbsents.length && !pctAbsents.length,
          JSON.stringify({ chAbsents, pctAbsents, vu: ecran.vu, ecran: tEcran.slice(0, 200) }));
        // l'identification imprimée est celle de la note du site (lot PDF-fix, 09/11/2026 : les soudures et le plancher
        // écrivaient « indice 0 » sous une note B) — la note semée ici dit indice B, chantier « Essai nuit »
        const indices = [...texte.matchAll(/\bindice\s*:?\s*([A-Z0-9])\b/gi)].map((m) => m[1]);
        verif(`note PDF · ${k} · ${fmt} : le PDF porte l'identification de la note du site — indice B (${indices.length} fois, aucun autre), chantier « Essai nuit »`,
          dl && indices.length >= 1 && indices.every((x) => x === 'B') && texte.includes('Essai nuit'), JSON.stringify({ indices: [...new Set(indices)] }));
        await g.screenshot({ path: path.join(OUT, `site_note_pdf_${k}_${fmt}.png`) });
        // (lot C, C5) les barres : la note dans ses TROIS options (brief § 9 : « Les deux », « Méthode ELS », « Eurocode 3 »), au PC —
        // la même note semée avec etat.impression ; le texte dans l'ordre du dessin (pdftotext sans -layout : les blocs dans leur
        // ordre). « Les deux » : la synthèse en bloc 2 (avant le détail des méthodes), les écarts, « Torsion non couverte » ; « ELS
        // seule » : ni Eurocode 3 ni synthèse, l'âme en « Contrôles complémentaires » ; « Eurocode 3 seul » : ni ELS ni écarts.
        if (k === 'profil' && fmt === 'pc' && dl) {
          const ATTENDU = {
            deux: { avec: ['Synthèse des deux méthodes', 'Écarts avec les classeurs du bureau', 'Méthode ELS (NBN B 51-001)', 'Eurocode 3 — NBN EN 1993-1-1'], sans: ['Contrôles complémentaires EN 1993-1-5'] },
            historique: { avec: ['Écarts avec les classeurs du bureau', 'Méthode ELS (NBN B 51-001)', 'Contrôles complémentaires EN 1993-1-5'], sans: ['Synthèse des deux méthodes', 'Eurocode 3 — NBN EN 1993-1-1'] },
            ec3: { avec: ['Eurocode 3 — NBN EN 1993-1-1'], sans: ['Synthèse des deux méthodes', 'Écarts avec les classeurs du bureau', 'Méthode ELS (NBN B 51-001)'] },
          };
          for (const imp of Object.keys(ATTENDU)) {
            const idI = `note-pdf-${k}-${imp}`;
            await g.evaluate(([id_, k_, etat_]) => {
              let notes = {};
              try { notes = JSON.parse(localStorage.getItem('stab.notes.v1') || '{}') || {}; } catch (e) { notes = {}; }
              notes[id_] = { id: id_, module: k_, nom: 'Contrôle note PDF', chantier: 'Essai nuit', dossier: '', indice: 'B', cree: Date.now(), modifie: Date.now(),
                             etat: etat_, resume: null, vignette: '' };
              localStorage.setItem('stab.notes.v1', JSON.stringify(notes));
            }, [idI, k, { ...riches.etats[k], impression: imp }]);
            await pretEcran(g, { apres: await ouvrir(g, `${BASE}/${MODS[k].page}?note=${idI}`) });
            await g.waitForFunction(() => { const r = document.getElementById('resultat'); return r && !r.querySelector('.attente') && r.textContent.trim().length > 20; }, null, { timeout: 60000 }).catch(() => {});
            // (lot C, intégration vague 2) les taux que l'écran MONTRE pour la barre active, lus comme l'œil les voit : la pastille
            // de chaque verdict, et sous celui de l'ELS le contrôle hérité quand il la dépasse (C4) — le taux de la méthode est le
            // plus grand des deux, celui que la note écrit (C5, R6 : le durable garde le défavorable)
            const vuI = norm(await g.evaluate(() => { const r = document.getElementById('resultat'); return r && r.checkVisibility({ visibilityProperty: true, opacityProperty: true }) ? r.innerText : ''; }));
            const lu = (re) => { const m = vuI.match(re); return m ? +m[1] : null; };
            const tcI = await tauxCartes(g);
            const ecrI = { els: tcI.els === null || tcI.els === undefined ? null : Math.max(tcI.els, lu(/\(contrôle hérité\) : (\d+)\s*%/) || 0),
                           ec3: tcI.ec3 === null || tcI.ec3 === undefined ? null : tcI.ec3 };
            // (l'écran n'affiche que la ou les méthodes de l'option — mise à jour 1 : le segment est la « Méthode affichée »,
            //  pour l'écran ET la note) : les taux qu'il FAUT lire sont ceux de l'option
            const lusI = { deux: ecrI.els !== null && ecrI.ec3 !== null, historique: ecrI.els !== null, ec3: ecrI.ec3 !== null }[imp];
            const dI = g.waitForEvent('download', { timeout: 180000 }).catch(() => null);
            await g.click(sel);
            const dlI = await dI;
            let brut = '';
            if (dlI) {
              const fI = path.join(OUT, `site_note_pdf_${k}_${imp}.pdf`);
              await dlI.saveAs(fI);
              brut = norm(cp.spawnSync('pdftotext', [fI, '-'], { encoding: 'utf8', maxBuffer: 1 << 26 }).stdout);
            }
            const a = ATTENDU[imp];
            const manquent = a.avec.filter((t) => !brut.includes(t));
            const deTrop = a.sans.filter((t) => brut.includes(t));
            // (lot C, intégration vague 2) le titre du bloc de la méthode ELS, pas sa suite : la planche a trois colonnes et pdftotext
            // lit la tête de la troisième (« Méthode ELS (NBN B 51-001) (suite) ») avant la fin de la deuxième (la synthèse, bloc 2)
            const titreEls = brut.search(/Méthode ELS \(NBN B 51-001\)(?! \(suite\))/);
            const ordre = imp !== 'deux' || (brut.indexOf('Synthèse des deux méthodes') > 0 && brut.indexOf('Synthèse des deux méthodes') < titreEls);
            const attenduI = { deux: `${ecrI.els} % ELS · ${ecrI.ec3} % Eurocode 3`, historique: `${ecrI.els} % ELS`, ec3: `${ecrI.ec3} % Eurocode 3` }[imp];
            verif(`note PDF · profil · pc · option « ${imp} » : le résumé de la barre active dit les taux de l'écran — « ${attenduI} » (ELS : sa pastille, ou le contrôle hérité écrit dessous quand il la dépasse)`,
              dlI && lusI && brut.includes(attenduI), JSON.stringify({ ecrI, ecran: vuI.slice(0, 260) }));
            // le résumé sous le nom de la barre : « … % ELS · … % Eurocode 3 » (les deux), les seuls taux de la méthode imprimée sinon
            const resume = { deux: /\d+ % ELS · \d+ % Eurocode 3/, historique: /\d+ % ELS/, ec3: /\d+ % Eurocode 3/ }[imp];
            verif(`note PDF · profil · pc · option « ${imp} » : la note sort, ses blocs y sont et les autres non, « Torsion non couverte »${imp === 'deux' ? ', la synthèse en bloc 2' : ''}, le résumé des taux`,
              dlI && !manquent.length && !deTrop.length && ordre && brut.includes('Torsion non couverte') && resume.test(brut)
              && (imp !== 'historique' || !/% Eurocode 3/.test(brut.slice(0, 600))),
              JSON.stringify({ manquent, deTrop, ordre, debut: brut.slice(0, 300) }));
          }
        }
      }
      verif(`note PDF · ${fmt} : aucune erreur JavaScript`, g.erreurs.length === 0, g.erreurs.join(' | ').slice(0, 400));
      await c.close();
    }
    console.log(`     temps de préparation de la note (du clic au téléchargement, la première de chaque format compte le chargement du paquet de la note) : ${temps.join(' · ')}`);
  }

  // ---------------------------------------------- le BUREAU : les projets, l'équipe, le journal (docs/site/PROJETS_EQUIPE.md)
  // Aux QUATRE formats, dans un navigateur neuf, le parcours entier : se présenter (les initiales proposées, la pastille),
  // créer un projet d'une ligne, y entrer, deux sous-projets à la suite, une note créée DEPUIS le sous-projet, la retrouver
  // dans le projet — VUE (au téléphone, la charte cachait la table des notes : un projet s'ouvrait vide, le 11/11/2026) —,
  // renommer le projet (ses notes suivent, l'adresse aussi), ranger la note ailleurs, un nom piégé écrit comme du texte, un
  // projet qui a des notes qu'on ne supprime pas ; puis l'équipe (ajouter, refuser des initiales prises, quatre lettres dans
  // une pastille allongée, la teinte, « je suis… »), et le retour à l'accueil. Ce que l'œil voit : rien ne dépasse de
  // l'écran, les pastilles sont RONDES et leurs initiales y tiennent, au doigt chaque cible fait 40 px. Filtre « bureau ».
  // Puis les RÔLES et les MODULES VÉRIFIÉS (docs/site/PROJETS_EQUIPE.md § 8) : le premier inscrit est administrateur, un
  // membre ne vérifie pas, un administrateur déclare deux modules vérifiés — la marque paraît sur la page Équipe, l'accueil,
  // le volet, « Nouvelle note », la recherche et au pied du résultat du module ; le calcul de l'un « change » (son empreinte
  // est réécrite dans le registre) : sa marque tombe partout. La recherche de l'accueil (clavier, accents, Ctrl K), la
  // pastille du poste au pied de la barre. Sept mutations du site le font rougir (docs, § 8.5).
  if (!FILTRE || FILTRE === 'bureau') {
    // le nombre de modules de CALCUL que l'accueil montre (ni masqués, ni absorbés par un autre) : lu dans la liste que la
    // page importe (js/modules.js), jamais écrit en dur — un module de plus ne fait plus rougir ces contrôles (14/11/2026 :
    // le Générateur SAF était le quinzième ; le harnais disait « 14 » à sept endroits)
    const N_CALC = Object.values(JSON.parse(require('fs').readFileSync(path.join(__dirname, 'js', 'modules.js'), 'utf8')
      .match(/export const MODULES = (\{.*\});?\s*$/m)[1])).filter((x) => !x.masque).length;
    const mesureBureau = (pg, large, zone) => pg.evaluate(({ large, zone }) => {
      const vis = (e) => !!e && e.checkVisibility({ visibilityProperty: true, opacityProperty: true });
      const hors = [];
      for (const e of document.querySelectorAll('main *')) {
        if (!vis(e)) continue;
        const r = e.getBoundingClientRect();
        if (!r.width || r.right <= large + 1) continue;
        let q = e.parentElement, excuse = false;
        while (q && q !== document.body) {
          if (/auto|scroll|hidden/.test(getComputedStyle(q).overflowX) && q.getBoundingClientRect().right <= large + 1) { excuse = true; break; }
          q = q.parentElement;
        }
        if (!excuse) hors.push(`${e.tagName.toLowerCase()}.${String(e.getAttribute('class') || '').slice(0, 24)} → ${Math.round(r.right)}`);
      }
      // les pastilles : rondes (ou allongées pour quatre ou cinq initiales), leurs initiales dedans, lisibles
      const pastilles = [...document.querySelectorAll('main .avatar')].filter(vis).map((a) => {
        const r = a.getBoundingClientRect(), cs = getComputedStyle(a);
        const g = document.createRange(); g.selectNodeContents(a);
        const t = g.getBoundingClientRect();
        const n = a.textContent.trim().length;
        return { ini: a.textContent.trim(), l: +r.width.toFixed(1), h: +r.height.toFixed(1), rond: parseFloat(cs.borderTopLeftRadius) >= Math.min(r.width, r.height) / 2 - 0.5 || cs.borderTopLeftRadius === '50%',
          dedans: !n || (t.width <= r.width - 2 && t.left >= r.left - 0.5 && t.right <= r.right + 0.5), police: parseFloat(cs.fontSize), n,
          clair: cs.color, fond: cs.backgroundColor };
      });
      // les cibles : ce qui se touche dans la zone (boutons, champs, menus, nœuds de l'arbre, lignes qui mènent quelque part)
      const cibles = [...document.querySelectorAll(zone)].filter(vis).map((e) => {
        const r = e.getBoundingClientRect();
        return [(e.getAttribute('aria-label') || e.getAttribute('title') || e.getAttribute('placeholder') || e.textContent || e.id || e.className).trim().slice(0, 26), Math.round(r.height), Math.round(r.width)];
      });
      return { page: document.documentElement.scrollWidth, hors: hors.slice(0, 6), nPastilles: pastilles.length, auDoigt: matchMedia('(pointer: coarse)').matches,
        pasRondes: pastilles.filter((x) => !x.rond || (x.n <= 3 && Math.abs(x.l - x.h) > 0.6) || (x.n >= 4 && x.l <= x.h)).slice(0, 4),
        debordent: pastilles.filter((x) => !x.dedans).slice(0, 4), petites: pastilles.filter((x) => x.n && x.police < 8).slice(0, 4),
        basses: cibles.filter((c) => c[1] < 40).slice(0, 8), etroites: cibles.filter((c) => c[2] < 40).slice(0, 8), nCibles: cibles.length };
    }, { large, zone });
    const ZONE_PROJETS = '.bu-top .btn, .bu-top .crumbs a, #pj button, #pj select, #pj input, #pj a.node, #pj a.btn, #pj a.bu-retour, #pj a.bu-tout, #pj summary, #pj a.bu-carte';
    const ZONE_EQUIPE = '.bu-team button, .bu-team select, .bu-team input';
    const ZONE_ACCUEIL = '.accueil .side button, .accueil .side input, .accueil .side a.btn, .accueil .side a.site, .accueil .side label.btn, .accueil .hello .bu-moi, .accueil .hello button, .accueil .hello .bigsearch, .accueil .sechead a.btn';
    const pretBureau = async (pg, page) => {
      await pg.waitForFunction((page) => document.body.dataset.page === page && document.body.dataset.ecran === 'pret', page, { timeout: 30000 });
      await pg.waitForTimeout(150);
    };
    const memoire = (pg) => pg.evaluate(() => {
      const lire = (k, d) => { try { return JSON.parse(localStorage.getItem(k)) ?? d; } catch (e) { return d; } };
      const notes = Object.values(lire('stab.notes.v1', {}));
      return { notes: notes.map((n) => ({ id: n.id, nom: n.nom, chantier: n.chantier, dossier: n.dossier, auteur: n.auteur && n.auteur.ini, par: n.par && n.par.ini, modifie: n.modifie })),
        journal: lire('stab.journal.v1', []).map((e) => [e.k, e.q && e.q.ini, (e.n && e.n.nom) || e.x || e.s || e.p || '']),
        projets: Object.values(lire('stab.projets.v1', {})).map((p) => [p.nom, p.sous, !!p.archive]), equipe: lire('stab.equipe.v1', { membres: {} }) };
    });
    const vuToast = (pg) => pg.evaluate(() => { const t = document.getElementById('toast'); return t && !t.hidden ? { texte: t.textContent, erreur: t.classList.contains('erreur') } : null; });
    const PIEGE = '<img src=x onerror=window.__xss=1>';
    // La photo de la page ENTIÈRE, puis la page rechargée. PIÈGE (mesuré le 11/11/2026) : pour photographier une page plus
    // haute que l'écran, Playwright change un instant les dimensions émulées — et Chromium en perd l'émulation tactile
    // (matchMedia('(pointer: coarse)') devient faux) jusqu'au document suivant. La page Équipe, atteinte SANS rechargement
    // (le menu) juste après une telle photo, était alors mesurée « à la souris » : champs de 36 px, teintes de 26 — un
    // rouge du harnais, pas du site (les deux autres formats tactiles, dont la page tenait dans l'écran, étaient verts).
    // Chaque mesure dit donc si le navigateur EST au doigt (auDoigt), et le contrôle l'exige.
    const photo = async (pg, nom, page) => {
      await pg.screenshot({ path: path.join(OUT, `site_bureau_${nom}.png`), fullPage: true });
      await pg.reload();
      await pretBureau(pg, page);
    };
    for (const [nomF, w, h, tel] of FORMATS_BIB) {
      const doigt = nomF !== 'pc';
      const c = await b.newContext({ viewport: { width: w, height: h }, deviceScaleFactor: 2, isMobile: tel, hasTouch: doigt });
      const g = await c.newPage();
      g.erreurs = [];
      g.on('pageerror', (e) => g.erreurs.push(e.message));
      // (hors de Cloudflare, l'adresse de connexion n'existe pas : le 404 du serveur local n'est pas une erreur du site)
      g.on('console', (m) => { if (m.type() === 'error' && !/\/cdn-cgi\/access\/get-identity$/.test(m.location().url || '')) g.erreurs.push(m.text().slice(0, 300)); });
      g.on('dialog', (d) => d.accept());
      // l'adresse de connexion : le PC la reçoit (comme derrière Cloudflare Access), le téléphone reçoit une page HTML (la
      // page de connexion), les tablettes rien (404) — dans les trois cas, se présenter marche
      if (nomF === 'pc') await c.route('**/cdn-cgi/access/get-identity', (r) => r.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ email: 'louis@bureau.example', name: 'x' }) }));
      if (nomF === 'tel') await c.route('**/cdn-cgi/access/get-identity', (r) => r.fulfill({ status: 200, contentType: 'text/html', body: '<html>connexion</html>' }));
      const menu = tel ? '.mnav' : '.nav';
      const dit = `bureau ${nomF}`;

      // ---- l'accueil d'un poste neuf : personne ne s'est présenté
      await g.goto(`${BASE}/`);
      await pretBureau(g, 'accueil');
      let a = await g.evaluate((menu) => {
        const vis = (e) => !!e && e.checkVisibility({ visibilityProperty: true, opacityProperty: true });
        const lien = (h) => { const e = document.querySelector(`${menu} a[href="${h}"]`); return !!e && vis(e) && e.getAttribute('aria-disabled') !== 'true' && !e.dataset.bientot; };
        return { projets: lien('projets'), equipe: lien('equipe'), parametres: lien('parametres'), qui: vis(document.querySelector('#ac-qui form[data-qui]')), moi: document.querySelector('#moi .avatar').textContent,
          inconnu: document.querySelector('#moi .avatar').classList.contains('inconnu'), bonjour: document.getElementById('bonjour').textContent,
          vide: document.getElementById('chantiers').textContent, champ: vis(document.getElementById('ac-projet')), creer: vis(document.getElementById('ac-projet-creer')) };
      }, menu);
      verif(`${dit} · accueil d'un poste neuf : le menu mène aux Projets, à l'Équipe et aux Paramètres (des liens, plus « bientôt » — lot 6) ; « Qui êtes-vous ? » se voit, la pastille est un « ? », aucun projet — le champ qui en crée un est là`,
        a.projets && a.equipe && a.parametres && a.qui && a.moi === '?' && a.inconnu && a.bonjour === 'Bonjour' && /Aucun projet/.test(a.vide) && a.champ && !a.creer, JSON.stringify(a));
      await photo(g, `${nomF}_accueil_neuf`, 'accueil');

      // ---- se présenter : le nom ; les initiales sont proposées (LLE), l'adresse préremplie quand le site la connaît
      await g.fill('#ac-qui [name="nom"]', 'Louis Lejeune');
      await g.waitForTimeout(nomF === 'pc' ? 400 : 150);
      a = await g.evaluate(() => { const f = document.querySelector('#ac-qui form'); return { ini: f.querySelector('[name="initiales"]').value, email: f.querySelector('[name="email"]').value,
        apercu: f.querySelector('[data-qui-pastille]').textContent }; });
      verif(`${dit} · se présenter : « Louis Lejeune » → les initiales proposées sont LLE, la pastille les montre à mesure ; l'adresse ${nomF === 'pc' ? 'de connexion préremplit le champ' : 'reste vide (le site ne la connaît pas ici)'}`,
        a.ini === 'LLE' && a.apercu === 'LLE' && a.email === (nomF === 'pc' ? 'louis@bureau.example' : ''), JSON.stringify(a));
      await g.click('#ac-qui button[type="submit"]');
      await g.waitForTimeout(250);
      a = await g.evaluate(() => { const p = document.querySelector('#moi .avatar'); const r = p.getBoundingClientRect();
        return { bonjour: document.getElementById('bonjour').textContent, moi: p.textContent, classe: p.className, rond: Math.abs(r.width - r.height) < 0.6 && r.width >= 40,
          qui: document.querySelector('#ac-qui').children.length, fil: [...document.querySelectorAll('#activite .feed')].map((f) => [f.querySelector('.avatar').textContent, f.querySelector('div').textContent]) }; });
      verif(`${dit} · présenté : « Bonjour Louis », la pastille LLE (ronde, dans sa teinte) mène à l'équipe, « Qui êtes-vous ? » a disparu, le journal dit « Vous avez rejoint l'équipe »`,
        a.bonjour === 'Bonjour Louis' && a.moi === 'LLE' && /\bc\d\b/.test(a.classe) && /\bn3\b/.test(a.classe) && a.rond && a.qui === 0
        && a.fil.length === 1 && a.fil[0][0] === 'LLE' && /^Vous avez rejoint l'équipe/.test(a.fil[0][1]), JSON.stringify(a));

      // ---- créer un projet : son nom, Entrée
      await g.fill('#ac-projet', '  Réalex ');
      a = { creer: await g.isVisible('#ac-projet-creer') };
      await g.press('#ac-projet', 'Enter');
      await g.waitForTimeout(200);
      Object.assign(a, await g.evaluate(() => ({ lignes: [...document.querySelectorAll('#chantiers a.site')].map((s) => [s.getAttribute('href'), s.querySelector('b').textContent, s.querySelector('.nb').textContent]),
        champ: document.getElementById('ac-projet').value, fil: document.querySelector('#activite .feed div').textContent })), { toast: await vuToast(g), m: await memoire(g) });
      verif(`${dit} · créer un projet depuis l'accueil : « Réalex », Entrée — il est dans la liste (0 note), le champ est vidé, le message le dit, le journal aussi (« Vous avez créé le projet Réalex »)`,
        a.creer && a.lignes.length === 1 && a.lignes[0][1] === 'Réalex' && a.lignes[0][2] === '0 note' && /^projets\?p=R/.test(a.lignes[0][0]) && a.champ === ''
        && a.toast && /Projet « Réalex » créé/.test(a.toast.texte) && /^Vous avez créé le projet Réalex/.test(a.fil) && JSON.stringify(a.m.projets) === '[["Réalex",[],false]]', JSON.stringify(a));

      // ---- entrer dans le projet (la navigation de l'application, sans rechargement)
      await g.evaluate(() => { window.__memePage = true; });
      await g.click('#chantiers a.site');
      await pretBureau(g, 'projets');
      a = await g.evaluate(() => { const vis = (e) => !!e && e.checkVisibility({ visibilityProperty: true, opacityProperty: true });
        return { memePage: window.__memePage === true, adresse: decodeURIComponent(location.pathname.split('/').pop() + location.search), vue: document.getElementById('pj').dataset.vue,
          titre: document.getElementById('pj-nom').value, titreVu: vis(document.getElementById('pj-nom')), fil: document.getElementById('pj-fil').textContent.replace(/\s+/g, ' ').trim(), docTitre: document.title,
          noteIci: vis(document.querySelector('[data-note-ici]')), sousChamp: vis(document.querySelector('form[data-creer-sous] input')), nouvelle: vis(document.getElementById('ouvrir-nouvelle')),
          importer: vis(document.querySelector('label[for="importer"]')) }; });
      verif(`${dit} · le projet s'ouvre sans recharger la page : son adresse (projets?p=Réalex), son nom en titre (modifiable), le fil « Projets › Réalex », « + Note », le champ d'un sous-projet ; « Nouvelle note » et l'import sont atteignables`,
        a.memePage && a.adresse === 'projets?p=Réalex' && a.vue === 'liste' && a.titre === 'Réalex' && a.titreVu && a.fil === 'Projets Réalex' && /^Réalex · Projets/.test(a.docTitre)
        && a.noteIci && a.sousChamp && a.nouvelle && a.importer, JSON.stringify(a));

      // ---- deux sous-projets à la suite : le nom, Entrée ; le champ garde la main
      await g.fill('form[data-creer-sous] input', 'Étude de la dalle');
      await g.press('form[data-creer-sous] input', 'Enter');
      await g.waitForTimeout(150);
      const main1 = await g.evaluate(() => document.activeElement && document.activeElement.closest('form[data-creer-sous]') !== null);
      await g.keyboard.type('Charpente');
      await g.keyboard.press('Enter');
      await g.waitForTimeout(150);
      a = await g.evaluate(() => ({ sous: [...document.querySelectorAll('.bu-sous-nom')].map((i) => i.value), noeuds: [...document.querySelectorAll('#pj-noeuds .node.l1')].map((n) => n.textContent) }));
      verif(`${dit} · deux sous-projets créés à la suite (le nom, Entrée ; le champ garde la main pour le suivant) : « Étude de la dalle », « Charpente »`,
        main1 && JSON.stringify(a.sous) === '["Étude de la dalle","Charpente"]' && JSON.stringify((await memoire(g)).projets) === '[["Réalex",["Étude de la dalle","Charpente"],false]]', JSON.stringify({ main1, ...a }));

      // ---- une note créée DEPUIS le sous-projet : le projet et le sous-projet sont déjà écrits
      await g.click('[data-note-ici="Étude de la dalle"]');
      await g.waitForTimeout(200);
      a = await g.evaluate(() => ({ ouverte: !document.getElementById('nouvelle').hidden, projet: document.getElementById('nn-chantier').value, sous: document.getElementById('nn-dossier').value,
        main: document.activeElement && document.activeElement.id, proposes: [...document.querySelectorAll('#nn-dossiers option')].map((o) => o.value) }));
      verif(`${dit} · « + Note » d'un sous-projet ouvre « Nouvelle note » DÉJÀ rangée : projet « Réalex », sous-projet « Étude de la dalle » ; le nom de la note attend ; les sous-projets connus sont proposés`,
        a.ouverte && a.projet === 'Réalex' && a.sous === 'Étude de la dalle' && a.main === 'nn-nom' && JSON.stringify(a.proposes) === '["Étude de la dalle","Charpente"]', JSON.stringify(a));
      await g.fill('#nn-nom', 'Poutres R+1');
      await g.click('#nouvelle .mopt[data-module="poutre"]');
      await g.click('#nn-creer');
      await g.waitForFunction(() => document.body.dataset.page === 'module' && /note=/.test(location.search), null, { timeout: 30000 });
      let m = await memoire(g);
      const idNote = m.notes[0] && m.notes[0].id;
      verif(`${dit} · la note est créée, RANGÉE et SIGNÉE : « Poutres R+1 », Réalex › Étude de la dalle, auteur LLE ; son établi s'ouvre ; le journal dit « a créé la note »`,
        m.notes.length === 1 && m.notes[0].nom === 'Poutres R+1' && m.notes[0].chantier === 'Réalex' && m.notes[0].dossier === 'Étude de la dalle' && m.notes[0].auteur === 'LLE'
        && JSON.stringify(m.journal[0]) === '["note.creee","LLE","Poutres R+1"]', JSON.stringify(m.notes) + JSON.stringify(m.journal.slice(0, 2)));
      // dans l'ÉTABLI (au PC, une fois) : « Classer la note… » parle des mêmes projets — les mots, les listes ; un nom écrit
      // en minuscules rejoint le sous-projet qui existe (« charpente » → « Charpente »), sans en créer un second
      if (nomF === 'pc') {
        await pretEcran(g);
        await g.click('.top [data-ranger]');
        await g.waitForTimeout(150);
        a = await g.evaluate(() => ({ libelles: [...document.querySelectorAll('#et-rangement label.et-rg-l')].map((l) => l.childNodes[0].textContent.trim()),
          projet: document.getElementById('et-rg-chantier').value, sous: document.getElementById('et-rg-dossier').value,
          projets: [...document.querySelectorAll('#et-rg-chantiers option')].map((o) => o.value), sousP: [...document.querySelectorAll('#et-rg-dossiers option')].map((o) => o.value),
          invites: [document.getElementById('et-rg-chantier').placeholder, document.getElementById('et-rg-dossier').placeholder] }));
        await g.fill('#et-rg-dossier', '  charpente ');
        await g.click('#et-rangement button[type="submit"]');
        await g.waitForTimeout(300);
        m = await memoire(g);
        verif(`${dit} · dans l'établi, « Classer la note… » range dans un PROJET et un SOUS-PROJET (les mêmes mots), propose ceux de la page des projets (Réalex ; Étude de la dalle, Charpente — même vide) ; « charpente » rejoint « Charpente » sans doublon`,
          a.libelles.includes('Projet') && a.libelles.includes('Sous-projet') && !a.libelles.includes('Chantier') && a.projet === 'Réalex' && a.sous === 'Étude de la dalle'
          && JSON.stringify(a.projets) === '["Réalex"]' && JSON.stringify(a.sousP) === '["Charpente","Étude de la dalle"]' && JSON.stringify(a.invites) === '["Sans projet","Sans sous-projet"]'
          && m.notes[0].dossier === 'Charpente' && JSON.stringify(m.projets) === '[["Réalex",["Étude de la dalle","Charpente"],false]]' && m.journal[0][0] === 'note.classee', JSON.stringify({ a, n: m.notes[0], p: m.projets, j: m.journal[0] }));
        // (la note retourne où le parcours l'attend)
        await g.click('.top [data-ranger]');
        await g.waitForTimeout(150);
        await g.fill('#et-rg-dossier', 'Étude de la dalle');
        await g.click('#et-rangement button[type="submit"]');
        await g.waitForTimeout(300);
      }

      // ---- de retour dans le projet : la note s'y VOIT (au téléphone, la table restait cachée : un projet « vide »)
      await g.goto(`${BASE}/projets?p=${encodeURIComponent('Réalex')}`);
      await pretBureau(g, 'projets');
      const dateAvant = (await memoire(g)).notes[0].modifie;
      a = await g.evaluate((large) => { const vis = (e) => !!e && e.checkVisibility({ visibilityProperty: true, opacityProperty: true });
        const l = document.querySelector('#pj-liste tr[data-note]'); const r = l ? l.getBoundingClientRect() : null;
        const nom = l && l.querySelector('.bu-n b'); const rn = nom ? nom.getBoundingClientRect() : null;
        return { ligne: vis(l), boite: r && [Math.round(r.left), Math.round(r.right), Math.round(r.height)], nom: nom && nom.textContent, nomVu: vis(nom) && rn.width > 30 && rn.right <= large,
          lien: l && l.querySelector('a').getAttribute('href'), pastille: l && [...l.querySelectorAll('.avatar')].filter(vis).map((x) => x.textContent), ranger: vis(l && l.querySelector('.bu-ranger')),
          groupe: l && l.closest('.bu-groupe') && l.closest('.bu-groupe').querySelector('.bu-sous-nom').value, sousTitre: document.querySelector('.bu-sous').textContent,
          volet: [...document.querySelectorAll('#pj-volet .feed')].map((f) => [f.querySelector('.avatar').textContent, f.querySelector('div').textContent]).filter((l) => / créé la note /.test(l[1])),
          faits: [...document.querySelectorAll('#pj-volet .facts dt')].map((d) => d.textContent), voletVu: vis(document.querySelector('#pj-volet .feed')) }; }, w);
      verif(`${dit} · le projet MONTRE sa note (vue à l'écran, dans l'écran) : « Poutres R+1 » sous « Étude de la dalle », la pastille LLE de son auteur, le menu « Ranger… » ; l'activité du projet se voit : « Vous avez créé la note Poutres R+1 »`,
        a.ligne && a.boite && a.boite[0] >= 0 && a.boite[1] <= w && a.boite[2] >= 40 && a.nom === 'Poutres R+1' && a.nomVu && /^poutre\?note=/.test(a.lien)
        && JSON.stringify(a.pastille) === '["LLE"]' && a.ranger && a.groupe === 'Étude de la dalle' && /^1 note · 2 sous-projets/.test(a.sousTitre)
        && a.voletVu && a.volet.length === 1 && a.volet[0][0] === 'LLE' && /^Vous avez créé la note Poutres R\+1 · Étude de la dalle/.test(a.volet[0][1]) && a.faits.includes('Y ont travaillé'), JSON.stringify(a));
      let mes = await mesureBureau(g, w, ZONE_PROJETS);
      verif(`${dit} · la page d'un projet : rien ne dépasse de l'écran (${w} px) ; les pastilles sont rondes, leurs initiales dedans${doigt ? ' ; au doigt, chaque cible fait 40 px au moins' : ''}`,
        mes.page <= w && !mes.hors.length && mes.nPastilles >= 3 && !mes.pasRondes.length && !mes.debordent.length && !mes.petites.length
        && mes.auDoigt === doigt && (!doigt || (!mes.basses.length && !mes.etroites.length && mes.nCibles >= 10)), JSON.stringify(mes));
      await photo(g, `${nomF}_projet`, 'projets');

      // ---- ranger la note dans un autre sous-projet : elle y passe, sans changer de date
      await g.selectOption(`.bu-ranger[data-ranger="${idNote}"]`, 's:Charpente');
      await g.waitForTimeout(200);
      m = await memoire(g);
      a = await g.evaluate(() => { const l = document.querySelector('#pj-liste tr[data-note]'); return l && l.closest('.bu-groupe').querySelector('.bu-sous-nom').value; });
      verif(`${dit} · « Ranger… » déplace la note dans « Charpente » : elle y est à l'écran et dans la mémoire, sa date n'a pas bougé, le journal dit « a rangé la note »`,
        a === 'Charpente' && m.notes[0].dossier === 'Charpente' && m.notes[0].chantier === 'Réalex' && m.notes[0].modifie === dateAvant && m.journal[0][0] === 'note.classee', JSON.stringify({ a, n: m.notes[0], j: m.journal[0] }));

      // ---- renommer le projet : on écrit par-dessus son titre ; ses notes suivent, l'adresse aussi
      await g.fill('#pj-nom', 'Réalex – Lot 2');
      await g.press('#pj-nom', 'Enter');
      await g.waitForTimeout(250);
      m = await memoire(g);
      a = await g.evaluate(() => ({ adresse: new URLSearchParams(location.search).get('p'), titre: document.getElementById('pj-nom').value, fil: document.getElementById('pj-fil').textContent.replace(/\s+/g, ' ').trim(),
        ligne: !!document.querySelector('#pj-liste tr[data-note]'), noeud: (document.querySelector('#pj-noeuds .node.chantier') || {}).textContent || '' }));
      verif(`${dit} · renommer le projet « Réalex – Lot 2 » : sa note suit (son « chantier » est réécrit, sans changer de date), l'adresse et le fil aussi ; le journal dit « a renommé le projet »`,
        a.adresse === 'Réalex – Lot 2' && a.titre === 'Réalex – Lot 2' && a.fil === 'Projets Réalex – Lot 2' && a.ligne && m.notes[0].chantier === 'Réalex – Lot 2' && m.notes[0].modifie === dateAvant
        && m.projets.length === 1 && m.projets[0][0] === 'Réalex – Lot 2' && m.journal[0][0] === 'projet.renomme', JSON.stringify({ a, n: m.notes[0], p: m.projets, j: m.journal[0] }));

      // ---- un projet qui a encore une note ne se supprime pas (on ne perd jamais une note en supprimant un projet)
      await g.click('.bu-menu > summary');
      await g.waitForTimeout(100);
      const menuVu = await g.evaluate((large) => { const e = document.querySelector('.bu-menu-c'); const r = e.getBoundingClientRect(); return e.checkVisibility() && r.left >= 0 && r.right <= large && r.width > 150; }, w);
      await g.click('[data-supprimer-projet]');
      await g.waitForTimeout(150);
      a = { toast: await vuToast(g), projets: (await memoire(g)).projets.length };
      verif(`${dit} · « ⋯ » s'ouvre dans l'écran ; supprimer un projet qui a encore une note est REFUSÉ, et dit pourquoi (« encore 1 note ») : rien n'est perdu`,
        menuVu && a.toast && a.toast.erreur && /encore 1 note/.test(a.toast.texte) && a.projets === 1, JSON.stringify({ menuVu, ...a }));

      // ---- la liste des projets : le champ cherche, puis crée — un nom PIÉGÉ est écrit comme du texte
      await g.goto(`${BASE}/projets`);
      await pretBureau(g, 'projets');
      await g.fill('#pj-champ', 'réal');
      await g.waitForTimeout(120);
      const cherche = await g.evaluate(() => ({ noeuds: [...document.querySelectorAll('#pj-noeuds a.node.chantier')].map((n) => n.querySelector('.bu-nn').textContent), creer: (document.querySelector('.bu-creer-n') || {}).textContent || '' }));
      await g.fill('#pj-champ', PIEGE);
      await g.waitForTimeout(120);
      const propose = await g.evaluate(() => ({ creer: (document.querySelector('.bu-creer-n') || {}).textContent || '', img: document.querySelectorAll('#pj img').length }));
      await g.press('#pj-champ', 'Enter');
      await g.waitForFunction(() => /p=/.test(location.search), null, { timeout: 10000 });
      await pretBureau(g, 'projets');
      a = await g.evaluate(() => ({ xss: window.__xss, img: document.querySelectorAll('main img, #toast img').length, titre: document.getElementById('pj-nom').value, fil: document.getElementById('pj-fil').textContent,
        volet: (document.querySelector('#pj-volet .feed div') || {}).textContent || '', docTitre: document.title }));
      verif(`${dit} · le champ de l'arbre CHERCHE (« réal » → Réalex – Lot 2, et propose de créer « réal ») puis CRÉE à Entrée ; un nom piégé (« <img onerror> ») est écrit comme du TEXTE partout — titre, fil, journal — et rien ne s'exécute`,
        JSON.stringify(cherche.noeuds) === '["Réalex – Lot 2"]' && /Créer « réal »/.test(cherche.creer) && propose.creer.includes(PIEGE) && propose.img === 0
        && a.xss === undefined && a.img === 0 && a.titre === PIEGE && a.fil.includes(PIEGE) && a.volet.includes(PIEGE), JSON.stringify({ cherche, propose, a }));
      // ce projet est vide : il se supprime (après confirmation), on revient à la liste
      await g.click('.bu-menu > summary');
      await g.click('[data-supprimer-projet]');
      await g.waitForFunction(() => !location.search, null, { timeout: 10000 });
      await pretBureau(g, 'projets');
      m = await memoire(g);
      a = await g.evaluate(() => { const vis = (e) => !!e && e.checkVisibility({ visibilityProperty: true, opacityProperty: true });
        return { vue: document.getElementById('pj').dataset.vue, noeuds: [...document.querySelectorAll('#pj-noeuds a.node')].filter(vis).map((n) => n.querySelector('.bu-nn').textContent),
          cartes: [...document.querySelectorAll('.bu-carte')].filter(vis).length, champ: vis(document.getElementById('pj-champ')), fil: vis(document.querySelector('#pj-volet .feed')) }; });
      verif(`${dit} · un projet VIDE se supprime ; la liste des projets : « Tous les projets », « Réalex – Lot 2 » — ${tel ? 'au téléphone, la liste seule (pas de cartes en double), son champ en tête' : 'l\'arbre à gauche, les cartes au centre'}, l'activité du bureau`,
        m.projets.length === 1 && a.vue === 'arbre' && JSON.stringify(a.noeuds) === '["Tous les projets","Réalex – Lot 2"]' && a.cartes === (tel ? 0 : 1) && a.champ && a.fil
        && m.journal[0][0] === 'projet.supprime', JSON.stringify({ a, p: m.projets, j: m.journal[0] }));
      mes = await mesureBureau(g, w, ZONE_PROJETS);
      verif(`${dit} · la liste des projets : rien ne dépasse de l'écran, pastilles rondes${doigt ? ', cibles de 40 px au moins' : ''}`,
        mes.page <= w && !mes.hors.length && !mes.pasRondes.length && !mes.debordent.length && mes.auDoigt === doigt && (!doigt || (!mes.basses.length && !mes.etroites.length)), JSON.stringify(mes));
      await photo(g, `${nomF}_projets`, 'projets');

      // ---- l'ÉQUIPE : moi, puis mes collègues
      await g.click(`${menu} a[href="equipe"]`);
      await pretBureau(g, 'equipe');
      a = await g.evaluate(() => ({ moi: document.querySelector('#eq-moi .avatar.xl').textContent, nom: document.querySelector('[data-moi="nom"]').value, ini: document.querySelector('[data-moi="initiales"]').value,
        email: document.querySelector('[data-moi="email"]').value, lignes: document.querySelectorAll('#eq-membres tr[data-membre]').length, vous: !!document.querySelector('#eq-membres .tag.pub'),
        titre: document.getElementById('eq-titre').textContent, journal: document.querySelectorAll('#eq-journal .feed').length, jours: document.querySelectorAll('#eq-journal .bu-jour').length }));
      verif(`${dit} · l'équipe (par le menu) : ma fiche (Louis Lejeune, LLE${nomF === 'pc' ? ', mon adresse' : ''}), « Membres · 1 » avec la mention « vous », le journal entier sous « Aujourd'hui »`,
        a.moi === 'LLE' && a.nom === 'Louis Lejeune' && a.ini === 'LLE' && a.email === (nomF === 'pc' ? 'louis@bureau.example' : '') && a.lignes === 1 && a.vous && a.titre === 'Membres · 1'
        && a.journal >= 7 && a.jours === 1, JSON.stringify(a));
      // ajouter Marie : ses initiales sont proposées ; puis quelqu'un qui en a QUATRE ; puis un refus (LLE est pris)
      await g.fill('#eq-nom', 'Marie Dubois');
      const iniMarie = await g.inputValue('#eq-ini');
      await g.fill('#eq-email', 'marie@bureau.example');
      await g.press('#eq-email', 'Enter');
      await g.waitForTimeout(150);
      await g.fill('#eq-nom', 'Anne Van den Broeck');
      const iniAnne = await g.inputValue('#eq-ini');
      await g.press('#eq-nom', 'Enter');
      await g.waitForTimeout(150);
      await g.fill('#eq-nom', 'Lucie Lebon');
      await g.fill('#eq-ini', 'lle');
      await g.press('#eq-ini', 'Enter');
      await g.waitForTimeout(150);
      a = await g.evaluate(() => { const vis = (e) => !!e && e.checkVisibility({ visibilityProperty: true, opacityProperty: true });
        const err = document.getElementById('eq-erreur');
        return { membres: [...document.querySelectorAll('#eq-membres tr[data-membre]')].map((t) => [t.querySelector('.who2 b').childNodes[0].textContent.trim(), t.querySelector('.avatar').textContent, t.querySelector('.who2 > div > span').textContent]),
          erreur: vis(err) && err.textContent, refus: !!document.querySelector('#eq-form .field.refus #eq-ini'), saisie: document.getElementById('eq-ini').value,
          longue: (() => { const p = [...document.querySelectorAll('#eq-membres .avatar')].find((x) => x.textContent === 'AVDB'); const r = p.getBoundingClientRect(); return [Math.round(r.width), Math.round(r.height)]; })(),
          noms: [...document.querySelectorAll('#eq-membres .who2 > div')].map((d) => Math.round(d.getBoundingClientRect().left)) }; });
      verif(`${dit} · ajouter des collègues : Marie Dubois (initiales proposées MDU, son adresse), Anne Van den Broeck (AVDB : quatre lettres, la pastille s'allonge, les noms restent alignés) ; « Lucie Lebon » avec LLE est REFUSÉE — « déjà celles de Louis Lejeune », le champ est marqué`,
        iniMarie === 'MDU' && iniAnne === 'AVDB' && JSON.stringify(a.membres.map((x) => x.slice(0, 2))) === '[["Anne Van den Broeck","AVDB"],["Louis Lejeune","LLE"],["Marie Dubois","MDU"]]'
        && a.membres[2][2] === 'marie@bureau.example' && /pas d'adresse/.test(a.membres[0][2]) && /LLE sont déjà celles de Louis Lejeune/.test(a.erreur || '') && a.refus && a.saisie === 'LLE'
        && a.longue[0] > a.longue[1] && new Set(a.noms).size === 1, JSON.stringify({ iniMarie, iniAnne, ...a }));
      // ma teinte, mes initiales (elles changent pour la suite ; ce qui est déjà signé garde LLE), « je suis… »
      await g.click('#eq-moi [data-teinte="3"]');
      await g.waitForTimeout(120);
      await g.fill('[data-moi="initiales"]', 'll');
      await g.press('[data-moi="initiales"]', 'Enter');
      await g.waitForTimeout(200);
      a = await g.evaluate(() => ({ moi: document.querySelector('#eq-moi .avatar.xl').textContent, classe: document.querySelector('#eq-moi .avatar.xl').className,
        allumee: (document.querySelector('#eq-moi [data-teinte].on') || { dataset: {} }).dataset.teinte, journal: [...new Set([...document.querySelectorAll('#eq-journal .feed > .avatar')].map((x) => x.textContent))] }));
      const sigNote = (await memoire(g)).notes[0];
      verif(`${dit} · ma fiche : la teinte choisie se voit (la 3), mes initiales deviennent LL — et ce que j'ai déjà signé GARDE « LLE » (la note, les lignes du journal : la signature est une copie du moment)`,
        a.moi === 'LL' && /\bc3\b/.test(a.classe) && /\bn2\b/.test(a.classe) && a.allumee === '3' && JSON.stringify(a.journal) === '["LLE"]' && sigNote.auteur === 'LLE', JSON.stringify({ a, sigNote }));
      const idMarie = await g.evaluate(() => [...document.querySelectorAll('#eq-jesuis option')].find((o) => /Marie/.test(o.textContent)).value);
      await g.selectOption('#eq-jesuis', idMarie);
      await g.waitForTimeout(150);
      const marie = await g.evaluate(() => [document.querySelector('#eq-moi .avatar.xl').textContent, document.querySelector('[data-moi="nom"]').value]);
      await g.click(`[data-voir="${idMarie}"]`);
      await g.waitForTimeout(120);
      const filtre = await g.evaluate(() => ({ puce: document.getElementById('eq-filtre').textContent, lignes: document.querySelectorAll('#eq-journal .feed').length, vide: (document.querySelector('#eq-journal .bu-vide') || {}).textContent || '' }));
      const idLouis = await g.evaluate(() => [...document.querySelectorAll('#eq-jesuis option')].find((o) => /Louis/.test(o.textContent)).value);
      await g.selectOption('#eq-jesuis', idLouis);
      await g.waitForTimeout(150);
      await g.click('#eq-filtre button');
      await g.waitForTimeout(120);
      a = await g.evaluate(() => ({ moi: document.querySelector('#eq-moi .avatar.xl').textContent, lignes: document.querySelectorAll('#eq-journal .feed').length, puce: document.getElementById('eq-filtre').textContent }));
      verif(`${dit} · « Ce n'est pas vous ? » passe le poste à Marie (MDU) puis me le rend ; l'horloge d'un membre ne montre QUE son activité (Marie : rien encore), sa puce rend le journal entier`,
        JSON.stringify(marie) === '["MDU","Marie Dubois"]' && /Marie/.test(filtre.puce) && filtre.lignes === 0 && /Marie n'a encore rien fait/.test(filtre.vide) && a.moi === 'LL' && a.lignes >= 9 && a.puce === '', JSON.stringify({ marie, filtre, a }));
      // ---- les RÔLES et les MODULES VÉRIFIÉS (docs/site/PROJETS_EQUIPE.md § 8) : le premier inscrit est administrateur ; lui
      // seul déclare un module vérifié ; la marque vaut pour le calcul du jour et tombe s'il change
      const jour = await g.evaluate(() => new Date().toLocaleDateString('fr-BE', { day: '2-digit', month: '2-digit', year: 'numeric' }));
      const etatEquipe = () => g.evaluate(() => { const vis = (e) => !!e && e.checkVisibility({ visibilityProperty: true, opacityProperty: true });
        return { roles: [...document.querySelectorAll('#eq-membres tr[data-membre]')].map((t) => [t.querySelector('.avatar').textContent, ((t.querySelector('.bu-mr .role') || {}).textContent || '').trim(), vis(t.querySelector('.bu-mr .role')), vis(t.querySelector('.bu-role-m'))]),
          nb: document.getElementById('eq-verif-nb').textContent,
          modules: [...document.querySelectorAll('#eq-modules tr[data-module-verif]')].map((t) => [t.dataset.moduleVerif, t.dataset.etat, ((t.querySelector('.bu-ve .valid') || {}).textContent || '').trim(), ((t.querySelector('.bu-vqui') || {}).textContent || '').trim(),
            [...t.querySelectorAll('.bu-vg button')].filter(vis).map((x) => x.textContent.trim()).join(), ((t.querySelector('.bu-ve .valid') || { dataset: {} }).dataset.niveau || ''),
            t.querySelector('.bu-ve .valid') ? getComputedStyle(t.querySelector('.bu-ve .valid')).color : '']),
          // (les jetons de la charte, résolus en couleurs : ce que l'œil voit se compare à eux)
          jetons: Object.fromEntries(['argent', 'or'].map((n) => { const i = document.createElement('i'); i.style.color = `var(--${n})`; document.body.appendChild(i); const c = getComputedStyle(i).color; i.remove(); return [n, c]; })),
          voletNiveaux: ['poutre', 'dalle', 'soudures'].map((k) => document.querySelector(`.modpanel [data-verifie="${k}"]`).dataset.niveau || ''),
          note: (document.querySelector('.bu-verif-note') || {}).textContent || '', menuRole: !!document.querySelector('#eq-membres form[data-edit] [name="role"]'),
          volet: ['poutre', 'dalle', 'soudures'].map((k) => !document.querySelector(`.modpanel [data-verifie="${k}"]`).hidden) }; });
      a = await etatEquipe();
      verif(`${dit} · les rôles : le premier inscrit du poste (moi) est Administrateur, Anne et Marie sont Membres — ${tel ? 'au téléphone, un écusson après le nom (la colonne « Rôle » s\'efface)' : 'une colonne « Rôle », lue'} ; aucun module n'est vérifié : ${N_CALC} lignes « À vérifier », chacune avec son bouton « Vérifier » (je suis administrateur)`,
        JSON.stringify(a.roles.map((r) => r.slice(0, 2))) === '[["AVDB","Membre"],["LL","Administrateur"],["MDU","Membre"]]' && a.roles.every((r) => r[2] === !tel)
        && JSON.stringify(a.roles.map((r) => r[3])) === JSON.stringify([false, tel, false]) && a.nb === `0 vérifié sur ${N_CALC}` && a.modules.length === N_CALC
        && a.modules.every((m) => m[1] === 'non' && m[2] === 'À vérifier' && m[3] === '' && m[4] === 'Vérifier') && /Vous êtes administrateur/.test(a.note) && !a.volet.includes(true), JSON.stringify(a));
      // Marie (membre) prend le poste : elle LIT les vérifications, elle n'en pose pas ; la fiche d'un collègue n'a pas de menu « Rôle »
      await g.selectOption('#eq-jesuis', idMarie);
      await g.waitForTimeout(150);
      await g.click(`#eq-membres [data-modifier="${idLouis}"]`);
      await g.waitForTimeout(120);
      const enMembre = await etatEquipe();
      await g.click('#eq-membres [data-annuler]');
      await g.selectOption('#eq-jesuis', idLouis);
      await g.waitForTimeout(150);
      verif(`${dit} · un MEMBRE lit les vérifications, il n'en pose pas : aucun bouton « Vérifier », la page dit pourquoi ; la fiche d'un collègue n'a pas de menu « Rôle »`,
        enMembre.modules.length === N_CALC && enMembre.modules.every((m) => m[4] === '') && /Seul un administrateur déclare un module vérifié/.test(enMembre.note) && !enMembre.menuRole,
        JSON.stringify({ note: enMembre.note, menuRole: enMembre.menuRole, gestes: enMembre.modules.map((m) => m[4]).join('') }));
      // administrateur : je déclare deux modules vérifiés (une confirmation dit ce qu'on affirme ; ce parcours l'accepte)
      await g.click('#eq-modules [data-verifier="poutre"]');
      await g.waitForTimeout(200);
      const toastVerif = await vuToast(g);
      await g.click('#eq-modules [data-verifier="dalle"]');
      await g.waitForTimeout(200);
      a = await etatEquipe();
      let lg = (cle) => a.modules.find((m) => m[0] === cle) || [];
      verif(`${dit} · un ADMINISTRATEUR déclare « Poutres béton armé » et « Dalles béton armé » vérifiés : la ligne dit « Vérifié », par qui (Louis Lejeune) et quand (${jour}), le bouton devient « Retirer », le compte passe à 2 sur ${N_CALC} ; le volet des modules les marque aussitôt — eux seuls`,
        toastVerif && !toastVerif.erreur && /Poutres béton armé » vérifié/.test(toastVerif.texte) && a.nb === `2 vérifiés sur ${N_CALC}` && lg('poutre')[1] === 'verifie' && lg('poutre')[2] === 'Vérifié'
        && lg('poutre')[3] === `LLLouis Lejeune · ${jour}` && lg('poutre')[4] === 'Retirer' && lg('dalle')[1] === 'verifie' && a.modules.filter((m) => m[1] === 'non').length === N_CALC - 2
        && JSON.stringify(a.volet) === '[true,true,false]', JSON.stringify({ toastVerif, nb: a.nb, poutre: lg('poutre'), dalle: lg('dalle'), volet: a.volet }));
      // le CALCUL d'un module change (l'empreinte du site n'est plus celle de la vérification) : la marque tombe d'elle-même
      // (le registre garde une LISTE par module, une ligne par administrateur — 14/11/2026)
      await g.evaluate(() => { const r = JSON.parse(localStorage.getItem('stab.verifications.v1')); r.dalle = r.dalle.map((v) => ({ ...v, version: '0123456789abcdef' })); localStorage.setItem('stab.verifications.v1', JSON.stringify(r)); });
      await g.reload();
      await pretBureau(g, 'equipe');
      a = await etatEquipe();
      verif(`${dit} · le calcul des dalles a CHANGÉ depuis sa vérification : la ligne dit « À revérifier » (on sait encore qui l'avait vérifié), le bouton « Revérifier », le compte retombe à 1 sur ${N_CALC}, le volet ne marque plus que la poutre — une marque ne certifie jamais un calcul que personne n'a relu`,
        a.nb === `1 vérifié sur ${N_CALC}` && lg('dalle')[1] === 'change' && lg('dalle')[2] === 'À revérifier' && lg('dalle')[3] === `LLLouis Lejeune · ${jour} · le calcul a changé depuis` && lg('dalle')[4] === 'Revérifier'
        && lg('poutre')[1] === 'verifie' && JSON.stringify(a.volet) === '[true,false,false]', JSON.stringify({ nb: a.nb, poutre: lg('poutre'), dalle: lg('dalle'), volet: a.volet }));
      // nommer Marie administrateur (le menu « Rôle » de sa fiche), lui reprendre le rôle, puis vouloir me retirer le mien
      const nommer = async (id, role) => { await g.click(`#eq-membres [data-modifier="${id}"]`); await g.waitForTimeout(120); await g.selectOption('#eq-membres form[data-edit] [name="role"]', role);
        await g.click('#eq-membres form[data-edit] button[type="submit"]'); await g.waitForTimeout(220); return vuToast(g); };
      const toastNomme = await nommer(idMarie, 'admin');
      const deuxAdmins = (await etatEquipe()).roles.map((r) => r[1]).join();
      // ARGENT puis OR (demande du propriétaire, 14/11/2026) : Marie, administrateur à son tour, prend le poste et vérifie AUSSI la
      // poutre que Louis a vérifiée — la marque devient dorée ; Louis, revenu, vérifie les soudures — argentées
      await g.selectOption('#eq-jesuis', idMarie);
      await g.waitForTimeout(150);
      const avantOr = await etatEquipe();
      await g.click('#eq-modules [data-verifier="poutre"]');
      await g.waitForTimeout(200);
      const toastOr = await vuToast(g);
      const enOr = await etatEquipe();
      await g.selectOption('#eq-jesuis', idLouis);
      await g.waitForTimeout(150);
      await g.click('#eq-modules [data-verifier="soudures"]');
      await g.waitForTimeout(200);
      const deuxNiveaux = await etatEquipe();
      const lgx = (e, cle) => e.modules.find((m) => m[0] === cle) || [];
      verif(`${dit} · ARGENT puis OR : Marie, administrateur à son tour, voit la poutre vérifiée par Louis — écusson argenté, « Vérifier aussi » ; elle la vérifie : « Vérifié deux fois », doré, les deux noms, il ne reste que « Retirer » ; Louis vérifie les soudures : argentées ; le volet suit — chaque couleur est celle de son jeton`,
        lgx(avantOr, 'poutre')[4] === 'Vérifier aussi,Retirer' && lgx(avantOr, 'poutre')[5] === 'argent' && lgx(avantOr, 'poutre')[6] === avantOr.jetons.argent
        && toastOr && !toastOr.erreur && /Poutres béton armé » vérifié deux fois : la marque est dorée/.test(toastOr.texte)
        && lgx(enOr, 'poutre')[2] === 'Vérifié deux fois' && lgx(enOr, 'poutre')[3] === `LLMDULouis Lejeune et Marie Dubois · ${jour}` && lgx(enOr, 'poutre')[4] === 'Retirer'
        && lgx(enOr, 'poutre')[5] === 'or' && lgx(enOr, 'poutre')[6] === enOr.jetons.or && enOr.jetons.or !== enOr.jetons.argent
        && lgx(deuxNiveaux, 'soudures')[2] === 'Vérifié' && lgx(deuxNiveaux, 'soudures')[5] === 'argent' && lgx(deuxNiveaux, 'soudures')[6] === deuxNiveaux.jetons.argent
        && lgx(deuxNiveaux, 'poutre')[4] === 'Retirer' && deuxNiveaux.nb === `2 vérifiés sur ${N_CALC}` && JSON.stringify(deuxNiveaux.voletNiveaux) === '["or","","argent"]',
        JSON.stringify({ avant: lgx(avantOr, 'poutre'), toastOr, or: lgx(enOr, 'poutre'), soudures: lgx(deuxNiveaux, 'soudures'), nb: deuxNiveaux.nb, jetons: deuxNiveaux.jetons, volet: deuxNiveaux.voletNiveaux }));
      // (pas de capture pleine page ici : elle fausse la mesure « au doigt » de la page, qui suit, jusqu'à la prochaine navigation ;
      //  la capture de la page Équipe, plus bas, montre déjà l'or et l'argent)
      await nommer(idMarie, 'membre');
      const toastRefus = await nommer(idLouis, 'membre');
      await g.click('#eq-membres [data-annuler]');
      await g.waitForTimeout(120);
      a = await etatEquipe();
      const lignesRoles = (await memoire(g)).journal.filter((l) => /^membre\./.test(l[0])).slice(0, 2);
      verif(`${dit} · un administrateur en nomme un autre (Marie) puis lui reprend le rôle — le journal dit les deux ; le DERNIER administrateur ne peut pas se retirer le sien : refusé, la raison est dite, rien ne change`,
        toastNomme && !toastNomme.erreur && deuxAdmins === 'Membre,Administrateur,Administrateur' && toastRefus && toastRefus.erreur && /toujours un administrateur/.test(toastRefus.texte)
        && a.roles.map((r) => r[1]).join() === 'Membre,Administrateur,Membre' && JSON.stringify(lignesRoles) === '[["membre.membre","LL","Marie Dubois"],["membre.admin","LL","Marie Dubois"]]',
        JSON.stringify({ toastNomme, toastRefus, deuxAdmins, roles: a.roles, lignesRoles }));
      mes = await mesureBureau(g, w, ZONE_EQUIPE);
      verif(`${dit} · la page Équipe : rien ne dépasse de l'écran (${w} px), les pastilles sont rondes (AVDB allongée), leurs initiales dedans${doigt ? ' ; au doigt, chaque cible fait 40 px au moins' : ''}`,
        mes.page <= w && !mes.hors.length && mes.nPastilles >= 12 && !mes.pasRondes.length && !mes.debordent.length && !mes.petites.length
        && mes.auDoigt === doigt && (!doigt || (!mes.basses.length && !mes.etroites.length && mes.nCibles >= 20)), JSON.stringify(mes));
      await g.screenshot({ path: path.join(OUT, `site_bureau_${nomF}_equipe.png`), fullPage: true });

      // ---- l'accueil, après : mes projets, l'activité avec les pastilles, la note à reprendre signée ; tout tient au rechargement
      await g.goto(`${BASE}/`);
      await pretBureau(g, 'accueil');
      a = await g.evaluate(() => { const vis = (e) => !!e && e.checkVisibility({ visibilityProperty: true, opacityProperty: true });
        return { bonjour: document.getElementById('bonjour').textContent, moi: document.querySelector('#moi .avatar').textContent,
          projets: [...document.querySelectorAll('#chantiers a.site')].map((s) => [s.querySelector('b').textContent, s.querySelector('.nb').textContent, [...s.querySelectorAll('.avatar')].filter(vis).map((x) => x.textContent).join()]),
          fil: [...document.querySelectorAll('#activite .feed')].filter(vis).map((f) => f.querySelector('.avatar').textContent + ' ' + f.querySelector('div').textContent.slice(0, 44)),
          carte: [...document.querySelectorAll('#recentes .rcard')].map((r) => [r.querySelector('.t').textContent, r.querySelector('.ou').textContent, (r.querySelector('.avatar') || {}).textContent]) }; });
      verif(`${dit} · l'accueil, intégré : « Bonjour Louis » et ma pastille (LL) ; le projet « Réalex – Lot 2 » (1 note, la pastille de qui y a travaillé) ; l'activité — six lignes au plus, chacune avec la pastille de son auteur (Marie, qui a vérifié la poutre, avec la sienne) ; la note à reprendre dit son projet et son auteur`,
        a.bonjour === 'Bonjour Louis' && a.moi === 'LL' && JSON.stringify(a.projets) === '[["Réalex – Lot 2","1 note","LLE"]]' && a.fil.length === 6
        && a.fil.every((l) => /^(LLE|LL) Vous avez |^MDU Marie a vérifié le module Poutres béton armé/.test(l)) && a.fil.filter((l) => /^MDU /.test(l)).length === 1
        && a.carte.length === 1 && a.carte[0][0] === 'Poutres R+1' && /Réalex – Lot 2 › Charpente/.test(a.carte[0][1]) && a.carte[0][2] === 'LLE', JSON.stringify(a));
      // ---- les détails de l'accueil : la marque des modules vérifiés, « Nouvelle note », le volet, la pastille du poste, la recherche
      a = await g.evaluate(() => { const vis = (e) => !!e && e.checkVisibility({ visibilityProperty: true, opacityProperty: true });
        const teinte = (n) => { const i = document.createElement('i'); i.style.color = `var(--${n})`; document.body.appendChild(i); const c = getComputedStyle(i).color; i.remove(); return c; };
        const vues = [...document.querySelectorAll('.accueil a.tile [data-verifie]')].filter(vis).map((e) => { const r = e.getBoundingClientRect(); return [e.dataset.verifie, e.title, Math.round(r.width), Math.round(r.height), e.dataset.niveau, getComputedStyle(e).color]; });
        const t = document.querySelector('.accueil a.tile[data-module="poutre"]').getBoundingClientRect(), m = document.querySelector('.accueil a.tile[data-module="poutre"] [data-verifie]').getBoundingClientRect();
        const leg = document.querySelector('.accueil .okleg');
        return { vues, n: document.querySelectorAll('.accueil a.tile [data-verifie]').length, dedans: m.left >= t.left && m.right <= t.right && m.top >= t.top && m.bottom <= t.bottom, legende: vis(leg) && leg.textContent.replace(/\s+/g, ' ').trim(),
          legendeTeintes: [...document.querySelectorAll('.accueil .okleg .okleg-i')].map((i) => [i.dataset.niveau, getComputedStyle(i.querySelector('svg')).color, vis(i.querySelector('svg'))]), jetons: { argent: teinte('argent-vif'), or: teinte('or-vif') } }; });
      const tuile = (cle) => a.vues.find((v) => v[0] === cle) || [];
      verif(`${dit} · l'accueil marque les modules VÉRIFIÉS, et eux seuls des ${N_CALC} : « Poutres béton armé » DORÉE (« Vérifié · LL, MDU · ${jour} »), « Soudures » ARGENTÉE (« Vérifié · LL · ${jour} ») — chaque marque dans sa tuile, 14 px au moins, de la couleur de son jeton ; « Dalles », dont le calcul a changé, ne la porte plus ; la légende montre les deux couleurs`,
        a.n === N_CALC && a.vues.length === 2 && tuile('poutre')[1] === `Vérifié · LL, MDU · ${jour}` && tuile('poutre')[4] === 'or' && tuile('poutre')[5] === a.jetons.or
        && tuile('soudures')[1] === `Vérifié · LL · ${jour}` && tuile('soudures')[4] === 'argent' && tuile('soudures')[5] === a.jetons.argent && a.jetons.or !== a.jetons.argent
        && a.vues.every((v) => v[2] >= 14 && v[3] >= 14) && a.dedans && a.legende === 'vérifié par un administrateur par deux'
        && JSON.stringify(a.legendeTeintes) === JSON.stringify([['argent', a.jetons.argent, true], ['or', a.jetons.or, true]]), JSON.stringify(a));
      await g.click('#ouvrir-nouvelle');
      await g.waitForTimeout(250);
      const dansNouvelle = await g.evaluate(() => { const vis = (e) => !!e && e.checkVisibility({ visibilityProperty: true, opacityProperty: true });
        return { ouverte: vis(document.querySelector('#nouvelle .mopt')), vues: [...document.querySelectorAll('#nouvelle .mopt [data-verifie]')].filter(vis).map((e) => e.dataset.verifie), n: document.querySelectorAll('#nouvelle .mopt [data-verifie]').length }; });
      await g.click('#nouvelle [data-fermer-modal]');
      await g.waitForTimeout(200);
      let volet = null, barre = null;
      if (!tel) {
        await g.click('.nav [data-modules]');
        await g.waitForTimeout(300);
        volet = await g.evaluate(() => { const vis = (e) => !!e && e.checkVisibility({ visibilityProperty: true, opacityProperty: true });
          const leg = document.querySelector('.modpanel .okleg');
          return { ouvert: vis(document.querySelector('.modpanel a.navitem')), vues: [...document.querySelectorAll('.modpanel [data-verifie]')].filter(vis).map((e) => [e.dataset.verifie, Math.round(e.getBoundingClientRect().width)]), legende: vis(leg) && leg.textContent.replace(/\s+/g, ' ').trim() }; });
        await g.click('.modpanel [data-modules]');
        await g.waitForTimeout(250);
        barre = await g.evaluate(() => { const e = document.querySelector('.nav [data-moi-rail]'), p = e.querySelector('.avatar'), n = document.querySelector('.nav').getBoundingClientRect();
          if (!p) return null;
          const r = p.getBoundingClientRect(), l = e.getBoundingClientRect();
          return { vu: p.checkVisibility({ visibilityProperty: true, opacityProperty: true }), ini: p.textContent, rond: Math.abs(r.width - r.height) < 0.6, dans: r.left >= n.left && r.right <= n.right && r.bottom <= innerHeight && r.top >= 0,
            href: e.getAttribute('href'), tip: e.dataset.tip, cible: [Math.round(l.width), Math.round(l.height)] }; });
      }
      verif(`${dit} · la même marque là où le module est nommé : « Nouvelle note » (la poutre et les soudures)${tel ? '' : ', le volet des modules (les mêmes ; sa légende « vérifié · par deux ») ; au pied de la barre, MA pastille (LL, ronde, dans la barre) mène à l\'équipe' + (doigt ? ' — une cible de 40 px' : '')}`,
        dansNouvelle.ouverte && dansNouvelle.n === N_CALC && JSON.stringify([...dansNouvelle.vues].sort()) === '["poutre","soudures"]'
        && (tel || (volet.ouvert && volet.vues.length === 2 && JSON.stringify(volet.vues.map((v) => v[0]).sort()) === '["poutre","soudures"]' && volet.vues.every((v) => v[1] >= 14) && volet.legende === 'vérifié par deux'
          && barre && barre.vu && barre.ini === 'LL' && barre.rond && barre.dans && barre.href === 'equipe' && /^Louis Lejeune/.test(barre.tip) && (!doigt || (barre.cible[0] >= 40 && barre.cible[1] >= 40)))),
        JSON.stringify({ dansNouvelle, volet, barre }));
      // la RECHERCHE : un module (vérifié : il le dit), une note, un projet ; le clavier ; rien ne porte ce nom
      const lireRecherche = () => g.evaluate(() => { const vis = (e) => !!e && e.checkVisibility({ visibilityProperty: true, opacityProperty: true });
        const bo = document.getElementById('ac-resultats'), r = bo.getBoundingClientRect(), ch = document.getElementById('ac-recherche').getBoundingClientRect();
        return { ouvert: vis(bo), boite: [Math.round(r.left), Math.round(r.right), Math.round(r.top - ch.bottom)], champ: [Math.round(ch.width), Math.round(ch.height)],
          lignes: [...bo.querySelectorAll('a.bu-res')].map((x) => [x.querySelector('.bu-res-t b').textContent, x.querySelector('.bu-res-t span').textContent, x.getAttribute('href'), x.classList.contains('on'), vis(x.querySelector('.ok')), Math.round(x.getBoundingClientRect().height)]),
          vide: (bo.querySelector('.bu-vide') || {}).textContent || '', etendu: document.getElementById('ac-recherche').getAttribute('aria-expanded'), saisie: document.getElementById('ac-recherche').value }; });
      await g.fill('#ac-recherche', 'pout');
      await g.waitForTimeout(150);
      a = await lireRecherche();
      await g.press('#ac-recherche', 'ArrowDown');
      const apresFleche = (await lireRecherche()).lignes.map((l) => l[3]);
      await g.press('#ac-recherche', 'Escape');
      const apresEchap = await lireRecherche();
      verif(`${dit} · la recherche de l'accueil, « pout » : le module « Poutres béton armé » d'abord (il dit qu'il est vérifié), « Poutres bois », la note « Poutres R+1 » (son module, son projet) — la liste s'ouvre sous le champ, dans l'écran${doigt ? ', des lignes de 40 px au moins' : ''} ; la flèche descend d'une ligne, Échap vide le champ et referme`,
        a.ouvert && a.etendu === 'true' && a.lignes.length === 3 && JSON.stringify(a.lignes[0].slice(0, 5)) === '["Poutres béton armé","Module · Béton","poutre",true,true]'
        && JSON.stringify(a.lignes[1].slice(0, 5)) === '["Poutres bois","Module · Autres","poutre-bois",false,false]' && a.lignes[2][0] === 'Poutres R+1' && /^Note · Poutres béton armé · Réalex – Lot 2/.test(a.lignes[2][1])
        && /^poutre\?note=/.test(a.lignes[2][2]) && a.boite[0] >= 0 && a.boite[1] <= w && a.boite[2] >= 0 && a.boite[2] <= 12 && (!doigt || (a.lignes.every((l) => l[5] >= 40) && a.champ[1] >= 40))
        && JSON.stringify(apresFleche) === '[false,true,false]' && !apresEchap.ouvert && apresEchap.saisie === '' && apresEchap.etendu === 'false', JSON.stringify({ a, apresFleche, apresEchap }));
      await g.fill('#ac-recherche', 'zzz');
      await g.waitForTimeout(120);
      const rien = await lireRecherche();
      if (nomF === 'pc') { await g.click('.accueil .h2'); await g.keyboard.press('Control+k'); }
      const auClavier = nomF !== 'pc' || await g.evaluate(() => document.activeElement && document.activeElement.id === 'ac-recherche');
      await g.fill('#ac-recherche', 'realex lot');
      await g.waitForTimeout(150);
      a = await lireRecherche();
      await g.press('#ac-recherche', 'Enter');
      // (si la recherche n'a rien trouvé, Entrée ne mène nulle part : le contrôle doit le DIRE, pas attendre une page qui ne viendra pas)
      const arrive = await g.waitForFunction(() => document.body.dataset.page === 'projets' && document.body.dataset.ecran === 'pret', null, { timeout: 8000 })
        .then(() => g.evaluate(() => ({ p: new URLSearchParams(location.search).get('p'), fil: document.getElementById('pj-fil').textContent.replace(/\s+/g, ' ').trim() })), () => ({ p: null, fil: '' }));
      verif(`${dit} · « zzz » : « Rien ne porte ce nom » ; « realex lot » (sans accent ni capitale) trouve le projet « Réalex – Lot 2 », et Entrée y mène${nomF === 'pc' ? ' ; Ctrl K rend la main au champ de recherche' : ''}`,
        rien.ouvert && !rien.lignes.length && /Rien ne porte ce nom/.test(rien.vide) && auClavier && a.lignes.length >= 1 && a.lignes[0][0] === 'Réalex – Lot 2' && /^Projet · 1 note/.test(a.lignes[0][1])
        && arrive.p === 'Réalex – Lot 2' && /Réalex – Lot 2/.test(arrive.fil), JSON.stringify({ rien: rien.vide, auClavier, lignes: a.lignes, arrive }));
      await g.goto(`${BASE}/`);
      await pretBureau(g, 'accueil');
      mes = await mesureBureau(g, w, ZONE_ACCUEIL);
      verif(`${dit} · l'accueil : rien ne dépasse de l'écran, les pastilles sont rondes${doigt ? ', les cibles des projets et de l\'activité font 40 px au moins' : ''}`,
        mes.page <= w && !mes.hors.filter((x) => !/rcard|thumb|body|\.t |\.m |\.ou|chip|supp|avatar/.test(x)).length && mes.nPastilles >= 8 && !mes.pasRondes.length && !mes.debordent.length
        && mes.auDoigt === doigt && (!doigt || (!mes.basses.length && !mes.etroites.length && mes.nCibles >= 6)), JSON.stringify(mes));
      await g.screenshot({ path: path.join(OUT, `site_bureau_${nomF}_accueil.png`), fullPage: true });
      // ---- DANS le module : au pied du cadre Résultat, « Module vérifié · LL · la date » — une ligne qu'on lit, aux quatre formats
      // (25/11/2026 : le CADRE du pied est retiré de tous les modules — nom du module, code couleur, « Module à vérifier » ; la
      //  ligne ne paraît plus que pour un module VÉRIFIÉ ou À REVÉRIFIER, posée sous le résultat, hors de ce qui défile. Le
      //  harnais SUIT : il la cherchait dans « .pfoot » et attendait « Module à vérifier » d'un module jamais vérifié.)
      const piedModule = async (adresse, sansMarque = false) => {
        await pretEcran(g, { apres: await ouvrir(g, `${BASE}/${adresse}`) });
        await g.waitForFunction(() => { const r = document.getElementById('resultat'); return r && !r.querySelector('.attente') && r.textContent.trim().length > 20; }, null, { timeout: 120000 }).catch(() => {});
        if (!sansMarque) await g.waitForSelector('#resultat > .et-verif', { timeout: 120000, state: 'attached' });
        if (tel) await g.click('.mtabs [data-onglet="resultat"]');
        await g.waitForTimeout(sansMarque ? 900 : 350);
        if (sansMarque) return g.evaluate(() => ({ n: document.querySelectorAll('#resultat .et-verif').length, pied: document.querySelectorAll('#resultat .pfoot, #resultat .legend').length,
          dit: /Module à vérifier|Module vérifié|Module à revérifier/.test(document.getElementById('resultat').textContent), resultat: document.getElementById('resultat').textContent.trim().length }));
        return g.evaluate(async () => { const e = document.querySelector('#resultat > .et-verif');
          // au BOUT de ce qu'on peut faire défiler (la page, et ce qui défile dedans) — comme on lit la fin d'un résultat ; « scrollIntoView »
          // la posait au ras du bas de l'écran, sous la barre des boutons du téléphone : présente dans le DOM, cachée à l'œil
          for (const d of [document.scrollingElement, ...[...document.querySelectorAll('*')].filter((x) => /(auto|scroll)/.test(getComputedStyle(x).overflowY) && x.scrollHeight > x.clientHeight + 2)]) d.scrollTop = d.scrollHeight;
          await new Promise((ok) => setTimeout(ok, 250));
          const r = e.getBoundingClientRect(), t = e.querySelector('.et-verif-t'), tr = t.getBoundingClientRect(), pied = document.getElementById('resultat').getBoundingClientRect();
          const dessus = document.elementFromPoint(tr.left + Math.min(20, tr.width / 2), tr.top + tr.height / 2);
          const icones = [...e.querySelectorAll('.et-verif-i')].filter((x) => x.checkVisibility({ visibilityProperty: true, opacityProperty: true })).map((x) => x.className.replace('et-verif-i ', ''));
          const teinte = (n) => { const i = document.createElement('i'); i.style.color = `var(--${n})`; document.body.appendChild(i); const c = getComputedStyle(i).color; i.remove(); return c; };
          return { vu: e.checkVisibility({ visibilityProperty: true, opacityProperty: true }), etat: e.dataset.etat, texte: t.textContent, titre: e.title, entier: t.scrollWidth <= t.clientWidth + 1, police: parseFloat(getComputedStyle(t).fontSize),
            niveau: e.dataset.niveau, couleur: getComputedStyle(e).color, jetons: { argent: teinte('argent'), or: teinte('or') },
            picto: (() => { const i = [...e.querySelectorAll('.et-verif-i')].find((x) => x.checkVisibility()); return i ? getComputedStyle(i).color : ''; })(), vifs: { argent: teinte('argent-vif'), or: teinte('or-vif') },
            dans: r.left >= pied.left - 1 && r.right <= pied.right + 1 && r.right <= innerWidth && tr.width > 40 && r.bottom <= innerHeight + 1 && !!dessus && e.contains(dessus),
            icones, n: document.querySelectorAll('#resultat .et-verif').length, cadre: document.querySelectorAll('#resultat .pfoot, #resultat .legend').length,
            boutons: e.querySelectorAll('button, a').length, auDoigt: matchMedia('(pointer: coarse)').matches }; });
      };
      const pv = await piedModule('poutre');
      verif(`${dit} · dans « Poutres béton armé », le pied du cadre Résultat dit « Module vérifié deux fois · LL, MDU · ${jour} », en OR : une seule ligne, lue en entier (11 px au moins), dans le cadre et dans l'écran, rien ne la recouvre au bout du défilement, son pictogramme — ni bouton ni lien (au doigt, un bouton du résultat doit faire 44 px)`,
        pv.vu && pv.etat === 'verifie' && pv.texte === `Module vérifié deux fois · LL, MDU · ${jour}` && /vérifié par Louis Lejeune et Marie Dubois/.test(pv.titre) && pv.entier && pv.police >= 11 && pv.dans
        && JSON.stringify(pv.icones) === '["et-verif-oui"]' && pv.niveau === 'or' && pv.couleur === pv.jetons.or && pv.picto === pv.vifs.or && pv.n === 1 && pv.cadre === 0 && pv.boutons === 0 && pv.auDoigt === doigt, JSON.stringify(pv));
      await g.screenshot({ path: path.join(OUT, `site_bureau_${nomF}_module_verifie.png`) });
      const ps = await piedModule('soudures');
      verif(`${dit} · dans « Soudures », vérifié par un seul administrateur : « Module vérifié · LL · ${jour} », en ARGENT, lu en entier, dans le cadre`,
        ps.vu && ps.etat === 'verifie' && ps.texte === `Module vérifié · LL · ${jour}` && /vérifié par Louis Lejeune le /.test(ps.titre) && ps.entier && ps.dans && ps.niveau === 'argent' && ps.couleur === ps.jetons.argent && ps.picto === ps.vifs.argent
        && ps.jetons.argent !== ps.jetons.or && JSON.stringify(ps.icones) === '["et-verif-oui"]', JSON.stringify(ps));
      await g.screenshot({ path: path.join(OUT, `site_bureau_${nomF}_module_argent.png`) });
      const pd = await piedModule('dalle'), pn = await piedModule('corniere', true);
      verif(`${dit} · « Dalles béton armé », dont le calcul a changé depuis sa vérification, dit « Module à revérifier » ; « Cornières », que personne n'a vérifié, ne porte AUCUNE marque (ni « Module à vérifier », ni cadre au pied) — jamais « vérifié »`,
        pd.vu && pd.etat === 'change' && pd.texte === 'Module à revérifier' && /son calcul a changé/.test(pd.titre) && JSON.stringify(pd.icones) === '["et-verif-non"]' && pd.dans && pd.entier && pd.cadre === 0
        && pn.n === 0 && pn.pied === 0 && !pn.dit && pn.resultat > 20, JSON.stringify({ pd, pn }));
      await g.goto(`${BASE}/`);
      await pretBureau(g, 'accueil');
      await g.reload();
      await pretBureau(g, 'accueil');
      a = await g.evaluate(() => [document.getElementById('bonjour').textContent, document.querySelectorAll('#chantiers a.site').length, document.querySelectorAll('#activite .feed').length]);
      verif(`${dit} · tout est enregistré dans ce navigateur : après un rechargement, « Bonjour Louis », le projet, l'activité sont là ; aucune erreur JavaScript de tout le parcours`,
        JSON.stringify(a) === '["Bonjour Louis",1,6]' && !g.erreurs.length, JSON.stringify(a) + ' ' + g.erreurs.join(' | ').slice(0, 300));

      // ---- (lot 6, 14/11/2026) la page PARAMÈTRES : le thème, puis le GABARIT DU BUREAU — la rubrique Options de chaque
      // module, rendue par le moteur ; un administrateur la change, une note NEUVE la reçoit, une note existante ne bouge
      // pas ; « Valeurs d'usine » l'efface. Ce que l'œil voit : rien ne dépasse, les cibles à 40 px au doigt, la valeur du
      // bureau encadrée (un contour mesuré)
      const ZONE_PARAM = '.pa-page button, .pa-page input:not([type=checkbox]), .pa-page select, .pa-page .case, .pa-page a';
      const gabaritLu = () => g.evaluate(() => { try { return JSON.parse(localStorage.getItem('stab.gabarit.v1') || 'null'); } catch (e) { return 'illisible'; } });
      const lirePage = () => g.evaluate(() => {
        const vis = (e) => !!e && e.checkVisibility({ visibilityProperty: true, opacityProperty: true });
        const carte = (k) => { const c = document.querySelector(`.pa-mod[data-gabarit="${k}"]`), z = c && c.querySelector(`[data-options="${k}"]`);
          return { vu: vis(c), chemins: z ? [...new Set([...z.querySelectorAll('[data-chemin]')].map((x) => x.dataset.chemin))].join() : '',
            ecarts: (c.querySelector('[data-ecarts]') || {}).textContent || '', usine: vis(c.querySelector('[data-usine]')),
            eteints: z ? z.querySelectorAll('input:disabled, select:disabled, button:disabled').length : -1,
            encadres: z ? [...z.querySelectorAll('.pa-bureau')].filter((x) => getComputedStyle(x).outlineStyle === 'solid' && parseFloat(getComputedStyle(x).outlineWidth) >= 2)
              .map((x) => (x.querySelector('[data-chemin]') || x).dataset.chemin) : [] }; };
        return { titres: [...document.querySelectorAll('.pa-mod .sechead .h3')].map((x) => Math.round(x.getBoundingClientRect().height)),
          theme: [...document.querySelectorAll('#pa-theme [data-theme-choix]')].map((x) => x.textContent + (x.classList.contains('on') ? '*' : '')).join(' | '),
          role: (document.getElementById('pa-role') || {}).textContent || '', poutre: carte('poutre'), dalle: carte('dalle') };
      });
      // (au PC : une note des dalles créée AVANT le gabarit — elle ne doit pas bouger)
      let avant = null;
      if (nomF === 'pc') {
        await g.goto(`${BASE}/dalle?nom=Avant%20le%20gabarit&chantier=R%C3%A9alex`);
        await g.waitForFunction(() => document.body.dataset.ecran === 'pret', null, { timeout: 120000 });
        avant = await g.evaluate(() => new URLSearchParams(location.search).get('note'));
      }
      await g.goto(`${BASE}/parametres`);
      await pretBureau(g, 'parametres');
      let pa = await lirePage();
      mes = await mesureBureau(g, w, ZONE_PARAM);
      verif(`${dit} · la page Paramètres : le thème (« Clair | Sombre | Comme l'appareil »), le gabarit du bureau — « Vous êtes administrateur » —, une carte par module avec SA rubrique Options rendue par le moteur (poutre : jeux, arrondi, γs, d_g, peau, taux ; dalles : γs, jeu, arrondi, couture, espacements), le nom de chaque module sur une ligne ; rien ne dépasse${doigt ? ', les cibles à 40 px au moins' : ''}`,
        /^Clair \| Sombre \| Comme l'appareil\*?$|Clair\*? \| Sombre\*? \| Comme l'appareil\*?/.test(pa.theme) && (pa.theme.match(/\*/g) || []).length === 1 && /^Vous êtes administrateur/.test(pa.role)
        && pa.poutre.vu && pa.poutre.chemins === 'jeu_premier_lit,jeu_entre_lits,arrondi,gamma_s,dg,peau_d,peau_smax,taux/actif' && pa.poutre.ecarts === "valeurs d'usine" && !pa.poutre.usine
        && pa.dalle.vu && pa.dalle.chemins === 'gamma_s,jeu_premier_lit,arrondi,pas_couture,espacements' && pa.dalle.ecarts === "valeurs d'usine" && pa.poutre.eteints === 0 && pa.dalle.eteints === 0
        && pa.titres.length === 2 && pa.titres.every((x) => x <= 32)
        && mes.page <= w && !mes.hors.length && mes.auDoigt === doigt && (!doigt || (!mes.basses.length && !mes.etroites.length && mes.nCibles >= 20)), JSON.stringify({ pa, mes }));
      // un administrateur change : la longueur de couture arrondie à 10 cm (un segment), et — au PC — le jeu de pose des dalles à 0,5 cm (un champ)
      const appui = async (sel) => { if (doigt) await g.tap(sel); else await g.click(sel); };
      await appui('[data-options="dalle"] button[data-chemin="pas_couture"][data-valeur="10.0"]');
      await g.waitForFunction(() => /2 valeurs|1 valeur/.test((document.querySelector('[data-ecarts="dalle"]') || {}).textContent || ''), null, { timeout: 30000 }).catch(() => {});
      if (nomF === 'pc') {
        const champ = '[data-options="dalle"] input[data-chemin="jeu_premier_lit"]';
        await g.click(champ);
        await g.keyboard.type('0,5');
        await g.keyboard.press('Enter');
        await g.waitForFunction(() => /2 valeurs/.test((document.querySelector('[data-ecarts="dalle"]') || {}).textContent || ''), null, { timeout: 30000 }).catch(() => {});
      }
      await g.waitForTimeout(200);
      pa = await lirePage();
      const gab1 = await gabaritLu();
      await g.screenshot({ path: path.join(OUT, `site_bureau_${nomF}_parametres.png`), fullPage: true });
      const attendu = nomF === 'pc' ? { jeu_premier_lit: 0.5, pas_couture: 10 } : { pas_couture: 10 };
      verif(`${dit} · Paramètres : un administrateur fixe la longueur de couture au 10 cm${nomF === 'pc' ? ' et le jeu de pose à 0,5 cm' : ''} — la page garde les ÉCARTS à l'usine, signés (LL) ; la carte le dit (« … du bureau, encadrée… »), le contrôle est ENCADRÉ (un contour de 2 px, mesuré), « Valeurs d'usine » paraît ; le nom du module reste sur une ligne`,
        pa.titres.every((x) => x <= 32) && !!gab1 && JSON.stringify(gab1.modules.dalle) === JSON.stringify(attendu) && !gab1.modules.poutre && gab1.par && gab1.par.ini === 'LL'
        && /du bureau, encadrée/.test(pa.dalle.ecarts) && pa.dalle.encadres.includes('pas_couture') && (nomF !== 'pc' || pa.dalle.encadres.includes('jeu_premier_lit')) && pa.dalle.usine,
        JSON.stringify({ gab1, dalle: pa.dalle }));
      if (nomF === 'pc') {
        // une note EXISTANTE ne bouge pas ; une note NEUVE reçoit le gabarit — et le calcul le suit (la couture au pas de 10 cm)
        const jeuNote = () => g.evaluate(() => { const id = new URLSearchParams(location.search).get('note'), n = JSON.parse(localStorage.getItem('stab.notes.v1') || '{}')[id];
          return n && n.etat && n.etat.dalles ? [n.etat.dalles[0].jeu_premier_lit, n.etat.pas_couture] : null; });
        await g.goto(`${BASE}/dalle?nom=Note%20du%20gabarit&chantier=R%C3%A9alex`);
        await g.waitForFunction(() => document.body.dataset.ecran === 'pret', null, { timeout: 120000 });
        const neuve = await jeuNote();
        if (!(await g.$eval('#donnees .sec[data-sec="dl"]', (x) => x.classList.contains('open')))) await g.click('#donnees .sec[data-sec="dl"] > .sechd');
        await g.click('#donnees button[data-chemin="type"][data-valeur="predalle"]');
        await g.waitForFunction(() => !document.querySelector('.calcule.on'), null, { timeout: 60000 });
        await g.waitForTimeout(200);
        const couture = await g.evaluate(() => ((document.querySelector('#donnees .et-cout-l') || {}).textContent || '').replace(/\s+/g, ' ').trim());
        const relue = avant ? await (async () => { await g.goto(`${BASE}/dalle?note=${encodeURIComponent(avant)}`);
          await g.waitForFunction(() => document.body.dataset.ecran === 'pret', null, { timeout: 120000 }); return jeuNote(); })() : 'pas de note « Avant le gabarit »';
        verif(`${dit} · une note NEUVE des dalles reçoit le gabarit (jeu de pose 0,5 cm, couture au 10 cm) et le calcul le suit — devenue prédalle, ses barres de couture font « 2 × 60 cm » ; une note EXISTANTE garde les siennes (1 cm)`,
          JSON.stringify(neuve) === '[0.5,10]' && /^2 × 60 cm/.test(couture) && Array.isArray(relue) && relue[0] === 1, JSON.stringify({ neuve, couture, relue }));
        // un MEMBRE lit le gabarit : contrôles éteints, pas de « Valeurs d'usine » (Louis devient « Marie », puis revient)
        const equipe0 = await g.evaluate(() => localStorage.getItem('stab.equipe.v1'));
        await g.evaluate(() => { const e = JSON.parse(localStorage.getItem('stab.equipe.v1')); const m = { id: 'membre-essai', nom: 'Paul Membre', email: '', initiales: 'PME', couleur: 4, cree: Date.now(), role: 'membre' };
          e.membres[m.id] = m; e.moi = m.id; localStorage.setItem('stab.equipe.v1', JSON.stringify(e)); });
        await g.goto(`${BASE}/parametres`);
        await pretBureau(g, 'parametres');
        const lu = await lirePage();
        await g.evaluate((e0) => localStorage.setItem('stab.equipe.v1', e0), equipe0);
        verif(`${dit} · un MEMBRE lit le gabarit : « Seul un administrateur change le gabarit : vous le lisez », chaque contrôle éteint, pas de « Valeurs d'usine » — la valeur du bureau reste encadrée`,
          /^Seul un administrateur change le gabarit : vous le lisez/.test(lu.role) && lu.dalle.eteints >= 10 && lu.poutre.eteints >= 10 && !lu.dalle.usine && lu.dalle.encadres.includes('pas_couture'),
          JSON.stringify(lu));
        await g.goto(`${BASE}/parametres`);
        await pretBureau(g, 'parametres');
      }
      // « Valeurs d'usine » : le module revient à l'usine (rien n'est gardé), la carte le dit ; le journal a ses deux gestes
      await appui('[data-usine="dalle"]');
      await g.waitForFunction(() => ((document.querySelector('[data-ecarts="dalle"]') || {}).textContent || '') === "valeurs d'usine", null, { timeout: 30000 }).catch(() => {});
      const gab2 = await gabaritLu();
      pa = await lirePage();
      const gestes = await g.evaluate(() => JSON.parse(localStorage.getItem('stab.journal.v1') || '[]').slice(0, 8).map((e) => `${e.k}:${e.x}`));
      verif(`${dit} · « Valeurs d'usine » : les dalles reviennent à l'usine (rien n'est gardé pour elles), la carte dit « valeurs d'usine », le bouton se retire ; le journal dit « a changé le gabarit du bureau : Dalles béton armé » puis « a rendu aux valeurs d'usine … » ; aucune erreur JavaScript`,
        !!gab2 && !gab2.modules.dalle && pa.dalle.ecarts === "valeurs d'usine" && !pa.dalle.usine && !pa.dalle.encadres.length
        && gestes[0] === 'gabarit.usine:Dalles béton armé' && gestes.includes('gabarit.change:Dalles béton armé') && !g.erreurs.length,
        JSON.stringify({ gab2, dalle: pa.dalle, gestes, erreurs: g.erreurs.slice(0, 3) }));
      await c.close();
    }
  }

  // ---------------------------------------------------------------- retour à l'accueil
  await p.goto(`${BASE}/index.html`);
  await p.waitForTimeout(300);
  const n = await p.$$eval('#recentes .rcard', (e) => e.length);
  // (les formats, « télécharger », « météo », la sonde, l'enregistrement, le pilote, l'envoi, les plaques, la bibliothèque, les assemblages (lot B) et le sol travaillent dans leurs propres navigateurs : leurs notes ne sont pas ici)
  // (« piege » seul n'en crée aucune : ses deux .stab s'ouvrent sans être écrits — un calcul ouvert n'écrit rien tant
  //  qu'on ne le modifie pas, décision D1 du 10/11/2026 — le contrôle rougissait sur ce filtre seul, avant le lot S4 déjà)
  if (!FILTRE.startsWith('formats') && !FILTRE.startsWith('note_pdf:') && !['telecharger', 'exporter', 'meteo', 'sonde', 'enregistrement', 'ouverture', 'pilote', 'envoi', 'plaques', 'doigt', 'bibliotheque', 'bibliotheque_acier', 'bibliotheque_autres', 'bureau', 'nappes', 'corniere', 'barres', 'assemblages', 'saf', 'sol', 'prix_grues', 'note_pdf', 'piege'].includes(FILTRE)) verif('accueil : les notes créées sont à reprendre', n >= 1, `${n} note(s)`);
  // une vignette est un dessin : un tableau (vue HTML d'un module de consultation) y serait coupé et illisible
  const vignettes = await p.$$eval('#recentes .rcard', (cs) => cs.map((c) => ({ page: c.getAttribute('href').split('?')[0],
    v: c.querySelector('.thumb').firstElementChild ? c.querySelector('.thumb').firstElementChild.tagName.toLowerCase() : '' })));
  verif('accueil : chaque vignette est un dessin ou reste vide, jamais un tableau', vignettes.every((x) => x.v === '' || x.v === 'svg'), JSON.stringify(vignettes));
  verif('accueil : la note d\'un module qui a un dessin le montre en vignette', vignettes.every((x) => !avecDessin.has(x.page) || x.v === 'svg'), JSON.stringify(vignettes));
  if (!FILTRE || ['garde', 'poutre'].includes(FILTRE)) verif('accueil : le chantier « Réalex » est listé', (await p.textContent('#chantiers')).includes('Réalex'));
  m = await mesure();
  verif('accueil : rien ne déborde, aucun nom coupé', !m.deborde && !m.coupes.length, m.coupes.join(', '));
  await capture('accueil');
  verif('aucune erreur JavaScript', erreurs.length === 0, erreurs.join(' | ').slice(0, 400));
  await b.close();
  // le passage complet joue AUSSI le filtre demarrage, à la fin (son navigateur à lui : celui du parcours est fermé), et
  // son verdict compte — un « non mesurable » compris : il est dit, et le code de sortie n'est pas 0
  let demarrage = { code: 0, ko: [], nonMesures: [] };
  if (!FILTRE) {
    console.log('---- demarrage (verifier_demarrage.js, tous les sous-filtres : le passage complet le joue aussi)');
    demarrage = await jouerDemarrage(sousFiltresDemarrage(FILTRE));
    console.log(`bilan du passage complet : parcours ${ko} KO · ${direBilanDemarrage(demarrage)}`);
  }
  process.exit(codeSortie(ko, demarrage));
};

// le parcours ne part que si ce fichier est lancé (node site/web/verifier_site.js …) ; chargé par require(), il ne rend
// que ses aides
if (require.main === module && !DELEGUE) principal();
module.exports = { pretEcran, echecEcran, bandeauErreur, bandeauDit, montage, ouvrir, proxyTravailleur, interceptees, SIGNAL_ABSENT, sousFiltresDemarrage, bilanDemarrage, codeSortie };
