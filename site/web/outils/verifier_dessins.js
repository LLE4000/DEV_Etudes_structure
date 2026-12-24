// LE BLOC « DESSINS » DU HARNAIS (lot DH, étape 5, E2b) : chaque vue SVG de chaque module, chaque dessin des bibliothèques, au
// PC, à la tablette et au téléphone, jugé sur ses PIXELS (juge_dessins.js) : aucun texte qui en touche un autre, qu'un fond ou un
// trait cache, qui se noie dans ce qu'il recouvre, qui sort du dessin, ni de moins de 9 px à l'écran. La règle, la méthode et les
// décisions : docs/site/DESSINS_ECRAN.md.
//
//   node site/web/verifier_site.js <base> <captures> dessins                    tous les modules, puis les bibliothèques
//   … dessins:<module>            un module (« dessins:sol »), ou une bibliothèque (« dessins:bibliotheque-acier »)
//   DESSINS_ETATS='-dur-|-ref-00$'   (variable d'environnement) ces états-là seulement : une passe courte, pour comparer deux sites
//
// Les comptes vont dans le dossier des captures : compte_dessins.jsonl (par module et par format), dessins_etats.jsonl (par état).
//
// LES ÉTATS joués : ceux de tests/etats_dessins_ecran.py — les cas de référence dont le dessin diffère, et des cas CONSTRUITS
// (noms longs, douze montants, huit sondages, cotes très petites, très grandes, négatives) —, semés dans la mémoire du navigateur
// et calculés par le vrai moteur (Pyodide). À chaque état : ses vues qu'aucun autre n'a montrées, puis les dessins qui sont ailleurs
// — un croquis dans un cadre de la note, une fenêtre de calcul (Générateur SAF). Aux premier et dernier états, la toile aussi en PLEIN
// ÉCRAN et dans une FENÊTRE ÉTROITE du PC : le dessin y tient entier ; un texte ne s'y juge pas à sa taille, on y zoome. La police :
// Inter, celle du site ; puis une police de SECOURS plus large (DejaVu Sans), au PC et au téléphone, sur les cas construits (les plus
// serrés) : là, un texte ne touche pas son voisin et ne sort pas non plus.
//
// LE JUGE FAIT SES PREUVES à chaque module, sur sa première vue : un texte cloné et décalé de 0,3 em, un fond peint après un texte,
// une tache de sa couleur sous un texte, un texte poussé hors du dessin, un texte de 6 px — les cinq fautes doivent être VUES, ou le
// bloc rougit (un juge aveugle dit toujours vert).
//
// Un outil : jamais chargé par une page. Il est appelé par verifier_site.js, qui lui passe son navigateur et ses aides.
const fs = require('fs'), path = require('path'), cp = require('child_process');
const JD = require('./juge_dessins.js');
const RACINE = path.join(__dirname, '..', '..', '..');
const PYTHON = process.env.PYTHON || (fs.existsSync('/usr/bin/python3.12') ? '/usr/bin/python3.12' : 'python3');
const FORMATS = {
  pc: { dit: 'PC', viewport: { width: 1440, height: 900 }, deviceScaleFactor: 2 },
  tablette: { dit: 'tablette', viewport: { width: 820, height: 1180 }, deviceScaleFactor: 2, hasTouch: true },
  telephone: { dit: 'téléphone', viewport: { width: 390, height: 844 }, deviceScaleFactor: 3, isMobile: true, hasTouch: true },
};
// au PC, une fenêtre étroite : la toile y est serrée et ne défile pas (api_web/dessin_formats.py, SERREES)
const FENETRE_ETROITE = { width: 1240, height: 800 };
// les formats où l'on rejoue avec la police de secours (la plus large qu'un poste ait à la place d'Inter)
const SECOURS = { police: 'DejaVu Sans', formats: ['pc', 'telephone'] };
const BIBLIOTHEQUES = ['bibliotheque-beton', 'bibliotheque-acier', 'bibliotheque-autres'];
const VIS = { visibilityProperty: true, opacityProperty: true };

// les états d'un module, joués par CPython : { etats, refus } (tests/etats_dessins_ecran.py : les états sur sa sortie, un cas
// construit que le moteur refuse sur sa sortie d'erreur)
function etatsDe(module) {
  const r = cp.spawnSync(PYTHON, [path.join(RACINE, 'tests', 'etats_dessins_ecran.py'), module], { encoding: 'utf8', maxBuffer: 1 << 28, cwd: RACINE });
  const refus = (r.stderr || '').split('\n').map((x) => x.trim()).filter(Boolean);
  let d = null;
  try { d = JSON.parse(r.stdout); } catch (e) { return { etats: [], refus: [`${module} : les états ne se jouent pas — ${refus.slice(-3).join(' ').slice(-400)}`] }; }
  return { etats: d[module] || [], refus: r.status ? refus : [] };
}
// les modules du registre du site (js/modules.js, généré par construire.py) : { clé: { page, … } }
function registre() {
  const src = fs.readFileSync(path.join(RACINE, 'site', 'web', 'js', 'modules.js'), 'utf8');
  return JSON.parse(src.match(/MODULES = (\{.*?\});/s)[1]);
}

// ---------------------------------------------------------------- les cinq témoins du juge, posés sur la vue ouverte
// ``quoi`` : la faute à faire sur le premier texte lisible (au moins trois lettres) de la scène ; rend ce texte, ou ''
const poserTemoin = (pg, racine, quoi) => pg.evaluate(([racine, quoi, VIS]) => {
  document.querySelectorAll('[data-jd-temoin]').forEach((e) => { if (e.dataset.jdTemoin === 'ajout') e.remove(); else { e.setAttribute('style', e.dataset.jdStyle || ''); e.removeAttribute('data-jd-temoin'); } });
  if (!quoi) return '';
  const affiche = (x) => { for (let e = x; e && e !== document.body; e = e.parentElement) if (getComputedStyle(e).display === 'none') return false; return x.checkVisibility(VIS); };
  const t = [...document.querySelectorAll(`${racine} svg text`)].find((x) => x.textContent.trim().length > 2 && affiche(x) && !x.getAttribute('transform')
    && x.getBoundingClientRect().width > 12);
  if (!t) return '';
  const em = parseFloat(getComputedStyle(t).fontSize), b = t.getBBox();
  if (quoi === 'touchent') {
    const c = t.cloneNode(true);
    c.setAttribute('transform', `translate(${0.3 * em} 0)`); c.setAttribute('data-jd-temoin', 'ajout'); c.removeAttribute('id');
    t.after(c);
  } else if (quoi === 'caché' || quoi === 'noyé') {
    // (la moitié du texte sous un fond blanc peint après lui ; ou posée sur une tache de sa propre couleur)
    const r = document.createElementNS('http://www.w3.org/2000/svg', 'rect');
    for (const [k, v] of Object.entries({ x: b.x, y: b.y, width: b.width / 2, height: b.height, fill: quoi === 'caché' ? '#ffffff' : getComputedStyle(t).fill, 'data-jd-temoin': 'ajout' })) r.setAttribute(k, v);
    if (quoi === 'caché') t.after(r); else { r.style.stroke = 'none'; t.before(r); t.dataset.jdStyle = t.getAttribute('style') || ''; t.dataset.jdTemoin = 'style'; t.style.stroke = 'none'; }
  } else {
    t.dataset.jdStyle = t.getAttribute('style') || ''; t.dataset.jdTemoin = 'style';
    if (quoi === 'petit') t.style.fontSize = `${(6 * em) / (t.getScreenCTM().a * em)}px`;
    else t.style.transform = `translate(${-3e4 / t.getScreenCTM().a}px, 0)`;
  }
  return t.textContent.trim();
}, [racine, quoi, VIS]);

async function preuvesDuJuge({ pg, juge, racine, verif, dit }) {
  const vues = [];
  for (const quoi of ['touchent', 'caché', 'noyé', 'hors', 'petit']) {
    const t = await poserTemoin(pg, racine, quoi);
    const r = t ? await JD.jugerPage(pg, juge, { racine }) : [];
    vues.push(`${quoi} ${t && r.some((s) => s.fautes.some((f) => f.motif === quoi)) ? 'vu' : `PAS VU${t ? ` (« ${t} »)` : ' (aucun texte)'}`}`);
  }
  await poserTemoin(pg, racine, '');
  verif(`${dit} · le juge fait ses preuves : un texte cloné et décalé de 0,3 em, un fond peint après un texte, une tache de sa couleur dessous, un texte hors du dessin, un texte de 6 px — chacun est vu`,
    vues.every((x) => x.endsWith(' vu')), vues.join(' ; '));
}

// ---------------------------------------------------------------- juger ce qui est à l'écran ; tenir le compte
const VIDE = () => ({ scenes: 0, textes: 0, touchent: 0, 'caché': 0, 'noyé': 0, hors: 0, petit: 0, 'non lu': 0 });
function ajouter(compte, cle, res) {
  const t = compte[cle] = compte[cle] || VIDE();
  for (const r of res) { t.scenes += 1; t.textes += r.textes; for (const f of r.fautes) t[f.motif] += 1; }
}
const direFautes = (res, secours) => res.flatMap((r) => r.fautes.filter((f) => !(secours && f.motif === 'petit')).map((f) => JD.dire(f)));

// ---------------------------------------------------------------- les dessins qui ne sont pas sur la toile
// [{ id, fenetre }] : un cadre de la note (« donnees », « resultat ») ou une fenêtre de calcul dont un dessin porte un texte
const ailleurs = (pg) => pg.evaluate(() => {
  const dessine = (r) => !!r && [...r.querySelectorAll('svg text')].some((t) => t.textContent.trim());
  return [...['donnees', 'resultat'].filter((i) => dessine(document.getElementById(i))).map((id) => ({ id, fenetre: false })),
    ...[...document.querySelectorAll('#volets .flyout[id]')].filter(dessine).map((f) => ({ id: f.id, fenetre: true }))];
});
// l'amener à l'écran par les gestes de la page : l'onglet du téléphone, les rubriques dépliées, la ligne qui ouvre la fenêtre ; false : elle
// ne s'est pas ouverte
const montrer = (pg, { id, fenetre }) => pg.evaluate(([id, fenetre]) => {
  const o = document.querySelector(`.mtabs [data-onglet="${fenetre ? 'resultat' : id}"]`);
  if (o && o.checkVisibility()) o.click();
  if (!fenetre) { document.querySelectorAll(`#${id} [aria-expanded="false"]`).forEach((b) => b.click()); return true; }
  const b = document.querySelector(`[data-calcul="${CSS.escape(id.replace(/^ck-/, ''))}"]`);
  if (b) b.click();
  return document.getElementById(id).classList.contains('on');
}, [id, fenetre]);

// ---------------------------------------------------------------- un module : ses états, ses vues, à un format
async function jouerModule({ b, BASE, OUT, verif, ouvrir, pretEcran, semerBasePrix, module, page, etats, format, police, compte }) {
  const F = FORMATS[format], dit = `dessins · ${module} · ${F.dit}${police ? ' · police de secours' : ''}`;
  const { dit: _dit, ...contexte } = F;
  const ctx = await b.newContext(contexte);
  if (module === 'prix_grues') await semerBasePrix(ctx);
  const notes = {};
  for (const x of etats) notes[x.id] = { id: x.id, module, nom: 'Essai des dessins', chantier: 'Harnais', dossier: '', indice: 'A', cree: 1, modifie: 1, etat: x.etat, resume: null, vignette: '' };
  // (les notes ne sont semées qu'une fois : l'écran les réécrit, sa mémoire reste la sienne)
  await ctx.addInitScript((notes) => { try { if (!localStorage.getItem('stab.notes.v1')) localStorage.setItem('stab.notes.v1', JSON.stringify(notes)); } catch (e) { /* le contrôle le dira */ } }, notes);
  if (police) {
    await ctx.addInitScript((p) => { document.addEventListener('DOMContentLoaded', () => { const s = document.createElement('style'); s.id = 'jd-police';
      s.textContent = `svg text, svg tspan { font-family: "${p}" !important; }`; document.documentElement.appendChild(s); }); }, police);
  }
  const pg = await ctx.newPage(), juge = await ctx.newPage(), erreurs = [];
  pg.on('pageerror', (e) => erreurs.push(e.message.slice(0, 200)));
  let premier = true;
  const vus = new Set();                                          // (les dessins hors de la toile déjà jugés : les mêmes d'un état à l'autre)
  for (const x of etats) {
    const fautes = [], sien = {}, vues_ = new Set();
    let n = { vues: 0, textes: 0 }, panne = '';
    // juger ce qui est sous ``racine`` ; ``ou`` : la toile en plein écran, ou une fenêtre étroite (la taille des textes n'y est pas jugée)
    const juger = async (racine, v, ou = '') => {
      const res = await JD.jugerPage(pg, juge, { racine,
        garder: async (sc, png) => fs.writeFileSync(path.join(OUT, `dessin_${x.id}_${v || 'vue'}_${format}${ou && `_${ou.replace(/\W+/g, '_')}`}${police ? '_secours' : ''}.png`), Buffer.from(png, 'base64')) });
      if (ou) for (const r of res) r.fautes = r.fautes.filter((f) => f.motif !== 'petit');
      ajouter(compte, `${module}|${format}${police ? '|secours' : ''}`, res);
      ajouter(sien, 'x', res);
      n.vues += res.length; n.textes += res.reduce((s, r) => s + r.textes, 0);
      if (res.length) vues_.add(v);
      const f = direFautes(res, !!police);
      if (f.length) fautes.push(`${v || 'vue'}${ou && ` (${ou})`} : ${f.slice(0, 6).join(' ; ')}${f.length > 6 ? ` … (${f.length})` : ''}`);
      return res;
    };
    try {
      const m0 = await ouvrir(pg, `${BASE}/${page}?note=${encodeURIComponent(x.id)}`);
      if (await pretEcran(pg, { apres: m0 }) !== 'pret') throw new Error("l'écran est en erreur");
      await pg.waitForFunction(() => !document.querySelector('.calcule.on'), null, { timeout: 120000 });
      await pg.evaluate(() => document.fonts.ready);
      if (F.isMobile) await pg.evaluate(() => { const o = document.querySelector('.mtabs [data-onglet="dessin"]'); if (o) o.click(); });
      const vues = await pg.$$eval('#vues [data-vue]', (bs) => bs.map((z) => z.dataset.vue));
      const ouvrirVue = async (v) => {
        if (v) await pg.evaluate((vv) => { const z = document.querySelector(`#vues [data-vue="${CSS.escape(vv)}"]`); if (z) z.click(); }, v);
        await pg.mouse.move(1, 1);
        await pg.waitForTimeout(120);
      };
      for (const v of vues.length ? x.vues : ['']) {
        await ouvrirVue(v);
        const res = await juger('#stage', v);
        if (premier && !police && res.some((r) => r.textes > 2)) { premier = false; await preuvesDuJuge({ pg, juge, racine: '#stage', verif, dit }); }
      }
      if (!police && (x === etats[0] || x === etats[etats.length - 1])) {
        const plein = (on) => pg.evaluate((on) => { const z = document.querySelector('[data-plein]'); if ((z.getAttribute('aria-pressed') === 'true') !== on) z.click(); }, on);
        const revoir = async (ou) => { for (const v of vues.length ? x.vues : ['']) { await ouvrirVue(v); await juger('#stage', v, ou); } };
        if (await pg.$('[data-plein]')) { await plein(true); await revoir('plein écran'); await plein(false); }
        if (format === 'pc') {
          await pg.setViewportSize(FENETRE_ETROITE);
          await pg.waitForTimeout(400);
          await pg.waitForFunction(() => !document.querySelector('.calcule.on'), null, { timeout: 120000 });
          await revoir('fenêtre étroite');
          await pg.setViewportSize(F.viewport);
        }
      }
      for (const lieu of await ailleurs(pg)) {
        if (!await montrer(pg, lieu)) { fautes.push(`« ${lieu.id} » ne s'ouvre pas`); continue; }
        await pg.waitForTimeout(150);
        const cle = await pg.evaluate(([id, VIS]) => [...document.querySelectorAll(`#${CSS.escape(id)} svg`)].filter((s) => s.querySelector('text') && s.checkVisibility(VIS)).map((s) => s.outerHTML).join(''), [lieu.id, VIS]);
        if (cle && !vus.has(cle)) { vus.add(cle); await juger(`#${lieu.id}`, lieu.id); }
        if (lieu.fenetre) await pg.evaluate((id) => { const z = document.querySelector(`#${CSS.escape(id)} [data-fermer]`); if (z) z.click(); }, lieu.id);
      }
      if (F.isMobile) await pg.evaluate(() => { const o = document.querySelector('.mtabs [data-onglet="dessin"]'); if (o) o.click(); });
      // (chaque vue où le moteur dessine un texte en montre un à l'écran)
      const muettes = vues.length ? x.vues.filter((v) => !vues_.has(v)) : [];
      if (muettes.length) fautes.push(`aucun dessin à l'écran : ${muettes.join(', ')}`);
    } catch (e) { panne = String(e.message || e).slice(0, 300); }
    fs.appendFileSync(path.join(OUT, 'dessins_etats.jsonl'), JSON.stringify({ module, format, police: police || '', etat: x.id, panne, ...(sien.x || VIDE()) }) + '\n');
    if (!x.vues.length) verif(`${dit} · ${x.nom} : ce module ne dessine aucun texte, rien à juger`, !panne && !n.vues, panne || `${n.vues} dessins à texte`);
    else {
      verif(`${dit} · ${x.nom} : aucun texte n'en touche un autre, n'est caché, ne sort du dessin${police ? '' : ', ne fait moins de 9 px'}`,
        !panne && !fautes.length && n.vues > 0, panne || (fautes.length ? fautes.join(' | ') : `${n.vues} vues, ${n.textes} textes`).slice(0, 1500));
    }
  }
  if (erreurs.length) verif(`${dit} : aucune erreur JavaScript`, false, erreurs.slice(0, 3).join(' | '));
  await ctx.close();
}

// ---------------------------------------------------------------- une bibliothèque : chaque rubrique, chaque élément qui se choisit
async function jouerBibliotheque({ b, BASE, OUT, verif, page, format, police, compte }) {
  const F = FORMATS[format], dit = `dessins · ${page} · ${F.dit}${police ? ' · police de secours' : ''}`;
  const { dit: _dit, ...contexte } = F;
  const ctx = await b.newContext(contexte);
  if (police) {
    await ctx.addInitScript((p) => { document.addEventListener('DOMContentLoaded', () => { const s = document.createElement('style'); s.id = 'jd-police';
      s.textContent = `svg text, svg tspan { font-family: "${p}" !important; }`; document.documentElement.appendChild(s); }); }, police);
  }
  const pg = await ctx.newPage(), juge = await ctx.newPage(), erreurs = [];
  pg.on('pageerror', (e) => erreurs.push(e.message.slice(0, 200)));
  await pg.goto(`${BASE}/${page}`);
  const calme = async () => { await pg.waitForFunction(() => { const c = document.querySelector('#bib-corps'); return c && c.getAttribute('aria-busy') !== 'true' && document.querySelector('.bib-m.on'); }, null, { timeout: 180000 });
    await pg.waitForTimeout(80); };
  await calme();
  const ouvrirRubrique = async (r) => { await pg.evaluate((x) => document.querySelector(`.bib-m[data-rubrique="${x}"]`).click(), r); await calme(); };
  const cliquer = (s) => pg.evaluate(([s, VIS]) => { const z = [...document.querySelectorAll('#bib-corps [data-sel]')].find((x) => x.dataset.sel === s && x.checkVisibility(VIS));
    if (z) z.dispatchEvent(new MouseEvent('click', { bubbles: true, cancelable: true })); return !!z; }, [s, VIS]);
  const vus = new Set();
  let premier = true;
  for (const r of await pg.$$eval('.bib-m[data-rubrique]', (bs) => bs.map((x) => x.dataset.rubrique))) {
    const fautes = []; let scenes = 0, textes = 0;
    const juger = async (nom) => {
      const cle = await pg.evaluate((VIS) => [...document.querySelectorAll('#bib-corps svg')].filter((s) => s.querySelector('text') && s.checkVisibility(VIS)).map((s) => s.outerHTML).join(''), VIS);
      if (!cle || vus.has(cle)) return;
      vus.add(cle);
      const res = await JD.jugerPage(pg, juge, { racine: '#bib-corps',
        garder: async (sc, png) => fs.writeFileSync(path.join(OUT, `dessin_${page}_${nom.replace(/[^\w-]+/g, '_')}_${format}${police ? '_secours' : ''}_${sc.s}.png`), Buffer.from(png, 'base64')) });
      ajouter(compte, `${page}|${format}${police ? '|secours' : ''}`, res);
      scenes += res.length; textes += res.reduce((s, x) => s + x.textes, 0);
      const f = direFautes(res, !!police);
      if (f.length) fautes.push(`${nom} : ${f.slice(0, 6).join(' ; ')}`);
      if (premier && !police && res.some((x) => x.textes > 2)) { premier = false; await preuvesDuJuge({ pg, juge, racine: '#bib-corps', verif, dit }); }
    };
    // ce qui se choisit dans la rubrique (une case, une fiche, un préréglage), un par un, depuis la rubrique telle qu'elle s'ouvre
    const parcourir = async (nom) => {
      const sels = await pg.$$eval('#bib-corps [data-sel]', (bs) => [...new Set(bs.filter((x) => x.checkVisibility()).map((x) => x.dataset.sel))]);
      const pas = Math.max(1, Math.ceil(sels.length / 48));                          // (un grand tableau : une case sur pas, 48 au plus)
      for (let i = 0; i < sels.length; i += pas) { if (await cliquer(sels[i])) { await calme(); await juger(`${nom} ${sels[i].slice(0, 60)}`); } else await ouvrirRubrique(r); }
    };
    await ouvrirRubrique(r);
    await juger(r);
    const segments = await pg.$$eval('#bib-barre [data-param] button[data-valeur]', (bs) => bs.map((x) => [x.closest('[data-param]').dataset.param, x.dataset.valeur]));
    await parcourir(r);
    for (const [param, val] of segments) {
      const ok = await pg.evaluate(([a, v]) => { const z = [...document.querySelectorAll('#bib-barre [data-param] button[data-valeur]')].find((x) => x.closest('[data-param]').dataset.param === a && x.dataset.valeur === v);
        if (z) z.click(); return !!z; }, [param, val]);
      if (!ok) continue;
      await calme(); await juger(`${r} ${param}=${val}`); await parcourir(`${r} ${param}=${val}`);
    }
    // les sections d'exemple de l'éditeur (« Section quelconque ») : la première scène porte ses cotes et le nom de ses axes
    const exemples = await pg.$$eval('#bib-corps [data-sq-exemple]', (bs) => [...new Set(bs.map((x) => x.dataset.sqExemple))]);
    for (const e of exemples) {
      await ouvrirRubrique(r);
      if (!await pg.evaluate((e) => { const z = document.querySelector(`#bib-corps [data-sq-exemple="${CSS.escape(e)}"]`); if (z) z.click(); return !!z; }, e)) continue;
      await pg.waitForSelector('[data-sq-matiere]', { state: 'attached', timeout: 60000 }).catch(() => {});
      await calme(); await pg.waitForTimeout(250); await juger(`${r} exemple ${e}`);
    }
    if (scenes || fautes.length) {
      verif(`${dit} · ${r} : aucun texte n'en touche un autre, n'est caché, ne sort du dessin${police ? '' : ', ne fait moins de 9 px'}`, !fautes.length,
        (fautes.length ? fautes.join(' | ') : `${scenes} dessins, ${textes} textes`).slice(0, 1800));
    }
  }
  if (erreurs.length) verif(`${dit} : aucune erreur JavaScript`, false, erreurs.slice(0, 3).join(' | '));
  await ctx.close();
}

// ---------------------------------------------------------------- le bloc
async function jouer({ b, BASE, OUT, verif, ouvrir, pretEcran, semerBasePrix, cle = '' }) {
  // (la page d'un module absorbé — la prédalle — renvoie à celle qui la sert : ses dessins sont jugés là)
  const MODS = Object.fromEntries(Object.entries(registre()).filter(([, m]) => !m.vers)), compte = {};
  const modules = cle ? (MODS[cle] ? [cle] : []) : Object.keys(MODS);
  const pages = cle ? BIBLIOTHEQUES.filter((x) => x === cle) : BIBLIOTHEQUES;
  if (cle) verif(`dessins : « ${cle} » est un module ou une bibliothèque du site`, modules.length + pages.length === 1, Object.keys(MODS).concat(BIBLIOTHEQUES).join(', '));
  // (l'application s'ouvre une fois : les états d'un module se suivent dans la même page, le moteur reste chargé)
  const passage = process.env.PASSAGE;
  process.env.PASSAGE = '1';
  try {
    for (const module of modules) {
      const { etats: tous, refus } = etatsDe(module);
      const etats = process.env.DESSINS_ETATS ? tous.filter((x) => new RegExp(process.env.DESSINS_ETATS).test(x.id)) : tous;
      if (refus.length) verif(`dessins · ${module} : chaque état construit est accepté par le moteur`, false, refus.join(' | ').slice(0, 900));
      if (!etats.length) { verif(`dessins · ${module} : des états à ouvrir (tests/etats_dessins_ecran.py)`, false); continue; }
      const commun = { b, BASE, OUT, verif, ouvrir, pretEcran, semerBasePrix, module, page: MODS[module].page, etats, compte };
      for (const format of Object.keys(FORMATS)) await jouerModule({ ...commun, format });
      const serres = etats.filter((x) => x.id.includes('-dur-'));
      for (const format of SECOURS.formats) await jouerModule({ ...commun, etats: serres.length ? serres : etats.slice(0, 1), format, police: SECOURS.police });
    }
  } finally { if (passage === undefined) delete process.env.PASSAGE; else process.env.PASSAGE = passage; }
  for (const page of pages) {
    for (const format of Object.keys(FORMATS)) await jouerBibliotheque({ b, BASE, OUT, verif, page, format, compte });
    for (const format of SECOURS.formats) await jouerBibliotheque({ b, BASE, OUT, verif, page, format, police: SECOURS.police, compte });
  }
  // le compte, une ligne par module et par format : le tableau de la mesure datée (docs/site/mesures/)
  for (const [k, t] of Object.entries(compte)) console.log(`..  compte dessins ${k.replace(/\|/g, ' · ')} : ${t.scenes} dessins, ${t.textes} textes — touchent ${t.touchent}, cachés ${t['caché']}, noyés ${t['noyé']}, hors ${t.hors}, moins de 9 px ${t.petit}, non lus ${t['non lu']}`);
  fs.appendFileSync(path.join(OUT, 'compte_dessins.jsonl'), Object.entries(compte).map(([k, t]) => JSON.stringify({ k, ...t })).join('\n') + '\n');
}

module.exports = { jouer, etatsDe, registre, FORMATS, SECOURS, BIBLIOTHEQUES };
