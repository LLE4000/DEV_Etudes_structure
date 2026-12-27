// LE BLOC « DESSINS » DU HARNAIS (lot DH, étape 5, E2b) : chaque vue SVG de chaque module, chaque dessin des bibliothèques, au
// PC, à la tablette et au téléphone, jugé sur ses PIXELS (juge_dessins.js) : aucun texte qui en touche un autre, qu'un fond ou un
// trait cache, qui se noie dans ce qu'il recouvre, qui sort du dessin, ni de moins de 9 px à l'écran. La règle, la méthode et les
// décisions : docs/site/DESSINS_ECRAN.md.
//
//   node site/web/verifier_site.js <base> <captures> dessins                    tous les modules, puis les bibliothèques
//   … dessins:<module>            un module (« dessins:sol »), ou une bibliothèque (« dessins:bibliotheque-acier »)
//   DESSINS_ETATS='-dur-|-ref-00$'   (variable d'environnement) ces états-là seulement : une passe courte, pour comparer deux sites
//   DESSINS_BREF=1                   (de même) les vues aux trois formats, sans plein écran, fenêtre étroite ni police de secours : un essai
//   DESSINS_PHOTOS=1                 (de même) la photo de CHAQUE dessin jugé, pour les regarder (sans elle : ceux qui ont une faute)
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
// LE JUGE FAIT SES PREUVES à chaque module, sur sa première vue, à un format (il tourne d'un module à l'autre) : un texte cloné et décalé de 0,3 em, un fond peint après un texte,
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
const PHOTOS = !!process.env.DESSINS_PHOTOS, BREF = !!process.env.DESSINS_BREF;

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
  // (27/12/2026, réunion de l'étape 5 — ni « suit » ni « a trouvé » : la SONDE se trompait. Le premier texte du plan du Générateur SAF
  //  est le HALO de « BX1 » — son contour blanc, sans remplissage, que le juge ne lit pas : les cinq témoins posés sur lui restaient
  //  « PAS VU ». Le témoin se pose sur un texte que le juge LIT : rempli, comme dans juge_dessins.relever)
  const rempli = (x) => { const cs = getComputedStyle(x); return cs.fill !== 'none' && cs.fill !== 'transparent' && parseFloat(cs.fillOpacity) !== 0; };
  const t = [...document.querySelectorAll(`${racine} svg text`)].find((x) => x.textContent.trim().length > 2 && affiche(x) && rempli(x) && !x.getAttribute('transform')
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
    // (« petit » : le texte et ses tspan — la reprise de la ligne après un indice porte sa propre taille)
    for (const e of quoi === 'petit' ? [t, ...t.querySelectorAll('tspan')] : [t]) {
      e.dataset.jdStyle = e.getAttribute('style') || ''; e.dataset.jdTemoin = 'style';
      if (quoi === 'petit') e.style.fontSize = `${6 / t.getScreenCTM().a}px`;
      else e.style.transform = `translate(${-3e4 / t.getScreenCTM().a}px, 0)`;
    }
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
// un texte SOUS LE PLI d'une boîte qui défile — elle-même dans une boîte qui coupe : la fenêtre de calcul d'un téléphone — n'est pas
// « hors » : on y arrive en faisant défiler ; le même, dans une boîte qui ne défile pas, est perdu. ``defile`` : null retire la preuve
const poserPli = (pg, defile) => pg.evaluate((defile) => {
  const vieux = document.getElementById('jd-pli');
  if (vieux) vieux.remove();
  if (defile === null) return;
  const d = document.body.appendChild(document.createElement('div'));
  d.id = 'jd-pli';
  d.style.cssText = 'position:fixed;left:0;top:0;width:300px;height:120px;overflow:hidden;background:#fff;z-index:2147483647';
  d.innerHTML = `<div style="height:120px;overflow:${defile ? 'auto' : 'hidden'}"><div style="height:101px"></div>`
    + '<svg viewBox="0 0 300 60" width="300" height="60" style="display:block"><text x="20" y="30" font-size="14" fill="#111111">sous le pli</text></svg><div style="height:200px"></div></div>';
}, defile);
async function preuveDuPli({ pg, juge, verif, dit }) {
  const hors = async (defile) => {
    await poserPli(pg, defile);
    const r = await JD.jugerPage(pg, juge, { racine: '#jd-pli' });
    return r.length === 1 && r[0].textes === 1 ? r[0].fautes.map((f) => f.motif).join(',') || 'aucune faute' : `scènes lues : ${r.length}`;
  };
  const a = await hors(true), z = await hors(false);
  await poserPli(pg, null);
  verif(`${dit} · le juge fait ses preuves : un texte sous le pli d'une boîte qui défile n'est pas « hors » ; le même, dans une boîte qui ne défile pas, l'est`,
    a === 'aucune faute' && z === 'hors', `elle défile : ${a} ; elle ne défile pas : ${z}`);
}
// un texte sous le BORD ESTOMPÉ d'une boîte qui défile de côté (css/site.css, [data-bords] : 28 px, le signal qu'il y a une suite) est
// pâli, pas perdu : ramené au milieu de la boîte, il est net ; le même, dans une boîte où rien ne défile, reste sous le voile — et il
// est dit. Le voile de la preuve est PLAT (il reste 0,32 de l'encre sur les 28 px du bord) et son texte rouge : chaque pixel de son
// cœur se voit encore (rouge contre le vert dont le juge le teint) et n'a plus son contraste — « noyé » en entier, « caché » en rien,
// le cas que le juge disait sans le relire. ``defile`` : null retire la preuve
const poserBord = (pg, defile) => pg.evaluate((defile) => {
  const vieux = document.getElementById('jd-bord');
  if (vieux) vieux.remove();
  if (defile === null) return;
  const d = document.body.appendChild(document.createElement('div'));
  d.id = 'jd-bord';
  d.style.cssText = 'position:fixed;left:0;top:0;width:300px;height:60px;background:#fff;z-index:2147483647';
  const masque = 'linear-gradient(90deg, #000 calc(100% - 28px), rgba(0, 0, 0, 0.32) calc(100% - 28px))', large = defile ? 900 : 300;
  d.innerHTML = `<div style="width:300px;overflow-x:auto;-webkit-mask-image:${masque};mask-image:${masque}">`
    + `<svg viewBox="0 0 ${large} 60" width="${large}" height="60" style="display:block"><text x="277" y="34" font-size="14" fill="#ff0000">47</text></svg></div>`;
}, defile);
async function preuveDuBord({ pg, juge, verif, dit }) {
  const lu = async (defile) => {
    await poserBord(pg, defile);
    const r = await JD.jugerPage(pg, juge, { racine: '#jd-bord' });
    return r.length === 1 && r[0].textes === 1 ? r[0].fautes.map((f) => f.motif).join(',') || 'aucune faute' : `scènes lues : ${r.length}`;
  };
  const a = await lu(true), z = await lu(false);
  await poserBord(pg, null);
  verif(`${dit} · le juge fait ses preuves : un texte pâli par le bord estompé d'une boîte qui défile de côté n'est pas « noyé » ; le même, là où rien ne défile, l'est`,
    a === 'aucune faute' && z === 'noyé', `elle défile : ${a} ; rien ne défile : ${z}`);
}
// la cote d'un UPN, tournée d'un quart de tour et fine (11,5 px, comme en plein écran au téléphone) : peinte SEULE sur un fond
// transparent, elle tombe à une fraction de pixel de sa place dans la scène ; le juge cherche son cœur à UN pixel près et ne la dit
// pas « cachée ». (Sans cette recherche, ce montage est dit caché à 21 % aux deux formats : mesuré le 27/12/2026. Ce qui couvre un
// texte pour de bon le couvre encore un pixel plus loin : le témoin « caché » des preuves le montre.) ``pose`` : false retire la preuve
const poserPixel = (pg, pose) => pg.evaluate((pose) => {
  const vieux = document.getElementById('jd-pixel');
  if (vieux) vieux.remove();
  if (!pose) return;
  const d = document.body.appendChild(document.createElement('div'));
  d.id = 'jd-pixel';
  d.style.cssText = 'position:fixed;left:0;top:0;width:200px;height:500px;background:#fff;z-index:2147483647';
  d.innerHTML = '<svg viewBox="0 0 255.102 637.755" width="200" height="500" style="display:block">'
    + '<text x="138.073" y="486.43" text-anchor="middle" font-size="14.72" fill="#15181F" transform="rotate(-90 138.073 486.43)">h = 320</text></svg>';
}, pose);
async function preuveDuPixel({ pg, juge, verif, dit }) {
  await poserPixel(pg, true);
  const r = await JD.jugerPage(pg, juge, { racine: '#jd-pixel' });
  await poserPixel(pg, false);
  const lu = r.length === 1 && r[0].textes === 1 ? r[0].fautes.map((f) => f.motif).join(',') || 'aucune faute' : `scènes lues : ${r.length}`;
  verif(`${dit} · le juge fait ses preuves : une cote fine, tournée d'un quart de tour, n'est pas « cachée » pour une fraction de pixel entre ses deux photos`,
    lu === 'aucune faute', lu);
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

// ---------------------------------------------------------------- les GESTES : ce qu'un dessin garde quand il se compose par feuille
// une pièce de chaque sorte — l'attribut qui la rend cliquable — et ce que son clic fait paraître ; [ce qui ne répond pas], sur la vue ouverte
const REPONSES = { 'data-sel': '.pc.et-sel, [data-cible].et-cible', 'data-plan-cote': 'input.sf-saisie', 'data-plan-pk': '#volets .flyout.on',
  'data-plan-champ': '#donnees .et-vise', 'data-calcul': '#volets .flyout.on' };
async function jouerGestes(pg, cdp, F, compte) {
  const muets = [];
  // le ZOOM agrandit le dessin et garde sa composition
  const lire = () => pg.evaluate((VIS) => { const s = document.querySelector('#stage .view.on .draw > svg');
    return s && { l: s.getBoundingClientRect().width, de: [...s.children].filter((x) => /^dx-/.test(x.getAttribute('class') || '') && x.checkVisibility(VIS)).map((x) => x.getAttribute('class')).join() }; }, VIS);
  const zoomer = (z) => pg.evaluate((z) => document.querySelector(`#zoom [data-zoom="${z}"]`).click(), z);
  const a = await lire();
  if (a && await pg.$('#zoom [data-zoom="plus"]')) {
    await zoomer('plus'); const g = await lire(); await zoomer('ajuster'); const r = await lire();
    if (!(g.l > 1.2 * a.l && g.de === a.de && Math.abs(r.l - a.l) < 1 && r.de === a.de)) muets.push(`le zoom : ${JSON.stringify([a, g, r])}`);
    else compte.zooms += 1;
  }
  for (const [sorte, reponse] of Object.entries(REPONSES)) {
    // la pièce se touche où l'œil la voit : un point de sa boîte tombe sur elle
    // (27/12/2026, réunion de l'étape 5 — ni « suit » ni « a trouvé » : la SONDE se trompait, une seconde fois. Elle visait un point
    //  à une FRACTION de pixel : le milieu d'un trait de cote de 0,5 px — la pièce « béton » de l'élévation du taux d'armature, dont
    //  le corps est sous ses zones — est « sur elle » pour ``elementFromPoint``, et le doigt, que le navigateur pose au pixel entier,
    //  tombe à côté : « son clic ne répond pas », à la tablette et au téléphone seulement. Elle vise désormais un pixel ENTIER : ce
    //  qu'elle lit est ce qu'elle touche, à la souris comme au doigt. Le contrôle des gestes du taux rougit sans cet arrondi.)
    const p = await pg.evaluate(([sorte, VIS]) => {
      const tous = [...document.querySelectorAll(`#stage .view.on .draw [${sorte}]`)].filter((e) => e.checkVisibility(VIS) && e.getBoundingClientRect().width > 0);
      for (const e of tous.slice(0, 12)) {
        e.scrollIntoView({ block: 'center', behavior: 'instant' });
        const r = e.getBoundingClientRect();
        for (let k = 0; k < 81; k += 1) {
          const i = (k * 40) % 81, x = Math.round(r.left + r.width * ((i % 9) + 0.5) / 9), y = Math.round(r.top + r.height * (Math.floor(i / 9) + 0.5) / 9), z = document.elementFromPoint(x, y);
          if (z && z.closest(`[${sorte}]`) === e) return { x, y, nom: e.getAttribute(sorte).slice(0, 60) };
        }
        // (27/12/2026, réunion de l'étape 5 — ni « suit » ni « a trouvé » : la SONDE se trompait. Une pièce faite de TRAITS FINS — les
        //  barres d'une couche dans le plan de la dalle, dix traits de 2 px tous les 24 px — laisse passer entre eux les 81 points de
        //  la grille de sa boîte : « aucune des 4 pièces ne se touche », sur un plan identique à celui de la version en ligne. Le
        //  milieu de chacun de ses traits est sur elle : on le sonde aussi)
        for (const f of [...e.querySelectorAll('*')].slice(0, 40)) {
          const q = f.getBoundingClientRect();
          if (!q.width && !q.height) continue;
          const x = Math.round(q.left + q.width / 2), y = Math.round(q.top + q.height / 2), z = document.elementFromPoint(x, y);
          if (z && z.closest(`[${sorte}]`) === e) return { x, y, nom: e.getAttribute(sorte).slice(0, 60) };
        }
      }
      return tous.length ? { muet: tous.length } : null;
    }, [sorte, VIS]);
    if (!p) continue;
    if (p.muet) { muets.push(`${sorte} : aucune des ${p.muet} pièces ne se touche`); continue; }
    if (F.hasTouch) {
      await cdp.send('Input.dispatchTouchEvent', { type: 'touchStart', touchPoints: [{ x: p.x, y: p.y }] });
      await cdp.send('Input.dispatchTouchEvent', { type: 'touchEnd', touchPoints: [] });
    } else await pg.mouse.click(p.x, p.y);
    if (await pg.waitForSelector(reponse, { state: 'attached', timeout: 5000 }).then(() => true, () => false)) compte.clics += 1;
    else muets.push(`${sorte} « ${p.nom} » : son clic ne répond pas`);
    await pg.keyboard.press('Escape');
    await pg.evaluate(() => { const z = document.querySelector('#volets .flyout.on [data-fermer]'); if (z) z.click(); const o = document.querySelector('.mtabs [data-onglet="dessin"]'); if (o && o.checkVisibility()) o.click(); });
    await pg.keyboard.press('Escape');
    await pg.waitForTimeout(80);
  }
  return muets;
}

// ---------------------------------------------------------------- un module : ses états, ses vues, aux trois formats
// changer de FORMAT sans rouvrir l'écran — la fenêtre, la densité, le doigt : ce que Playwright demande au navigateur quand il crée une
// page de ce format (le moteur ne se charge qu'une fois par module, un état ne se calcule qu'une fois)
async function mettreAuFormat(cdp, F, { width, height } = F.viewport) {
  await cdp.send('Emulation.setDeviceMetricsOverride', { width, height, screenWidth: width, screenHeight: height, deviceScaleFactor: F.deviceScaleFactor, mobile: !!F.isMobile,
    screenOrientation: F.isMobile ? { angle: 0, type: 'portraitPrimary' } : { angle: 0, type: 'landscapePrimary' } });
  await cdp.send('Emulation.setTouchEmulationEnabled', { enabled: !!F.hasTouch });
}
const mettrePolice = (pg, police) => pg.evaluate((p) => {
  const s = document.getElementById('jd-police') || document.documentElement.appendChild(Object.assign(document.createElement('style'), { id: 'jd-police' }));
  s.textContent = p ? `svg text, svg tspan { font-family: "${p}" !important; }` : '';
}, police);

async function jouerModule({ b, BASE, OUT, verif, ouvrir, pretEcran, semerBasePrix, module, page, etats, temoin, compte }) {
  const ctx = await b.newContext({ viewport: FORMATS.pc.viewport, deviceScaleFactor: FORMATS.pc.deviceScaleFactor });
  if (module === 'prix_grues') await semerBasePrix(ctx);
  const notes = {};
  for (const x of etats) notes[x.id] = { id: x.id, module, nom: 'Essai des dessins', chantier: 'Harnais', dossier: '', indice: 'A', cree: 1, modifie: 1, etat: x.etat, resume: null, vignette: '' };
  // (les notes ne sont semées qu'une fois : l'écran les réécrit, sa mémoire reste la sienne)
  await ctx.addInitScript((notes) => { try { if (!localStorage.getItem('stab.notes.v1')) localStorage.setItem('stab.notes.v1', JSON.stringify(notes)); } catch (e) { /* le contrôle le dira */ } }, notes);
  const pg = await ctx.newPage(), juge = await ctx.newPage(), cdp = await ctx.newCDPSession(pg), erreurs = [];
  pg.on('pageerror', (e) => erreurs.push(e.message.slice(0, 200)));
  const vus = new Set();                                          // les dessins hors de la toile déjà jugés
  let prouve = false;                                             // le juge a fait ses preuves (au format ``temoin``)
  const calme = async (ms = 120) => { await pg.waitForTimeout(ms); await pg.waitForFunction(() => !document.querySelector('.calcule.on'), null, { timeout: 120000 }); };
  // (une soudure redessine à la taille de sa toile, 250 ms après qu'elle a changé)
  const poser = async (F, taille) => { await mettreAuFormat(cdp, F, taille); await calme(module === 'soudures' ? 450 : 150); };
  const serres = etats.filter((x) => x.id.includes('-dur-'));
  const secours = BREF ? [] : serres.length ? serres : etats.slice(0, 1);

  for (const x of etats) {
    let panne = '';
    try {
      await poser(FORMATS.pc);
      const m0 = await ouvrir(pg, `${BASE}/${page}?note=${encodeURIComponent(x.id)}`);
      if (await pretEcran(pg, { apres: m0 }) !== 'pret') throw new Error("l'écran est en erreur");
      await calme(0);
      await pg.evaluate(() => document.fonts.ready);
    } catch (e) { panne = String(e.message || e).slice(0, 300); }
    for (const format of Object.keys(FORMATS)) {
      if (!panne) await poser(FORMATS[format]);
      await tour(x, format, '', panne);
      if (secours.includes(x) && SECOURS.formats.includes(format)) await tour(x, format, SECOURS.police, panne);
    }
  }
  if (erreurs.length) verif(`dessins · ${module} : aucune erreur JavaScript`, false, erreurs.slice(0, 3).join(' | '));
  await ctx.close();

  // les vues d'un état à un format, dans la police du site ou celle de secours
  async function tour(x, format, police, avant) {
    const F = FORMATS[format], dit = `dessins · ${module} · ${F.dit}${police ? ' · police de secours' : ''}`;
    const fautes = [], sien = {}, vues_ = new Set();
    let n = { vues: 0, textes: 0 }, panne = avant;
    // juger ce qui est sous ``racine`` ; ``ou`` : la toile en plein écran, ou une fenêtre étroite (la taille des textes n'y est pas jugée)
    const juger = async (racine, v, ou = '') => {
      const res = await JD.jugerPage(pg, juge, { racine, tout: PHOTOS && !police,
        garder: async (sc, png, i) => fs.writeFileSync(path.join(OUT, `dessin_${x.id}_${v || 'vue'}_${format}${ou && `_${ou.replace(/\W+/g, '_')}`}${police ? '_secours' : ''}${i ? `_${i}` : ''}.png`), Buffer.from(png, 'base64')) });
      if (ou) for (const r of res) r.fautes = r.fautes.filter((f) => f.motif !== 'petit');
      ajouter(compte, `${module}|${format}${police ? '|secours' : ''}`, res);
      ajouter(sien, 'x', res);
      n.vues += res.length; n.textes += res.reduce((s, r) => s + r.textes, 0);
      if (res.length) vues_.add(v);
      const f = direFautes(res, !!police);
      if (f.length) fautes.push(`${v || 'vue'}${ou && ` (${ou})`} : ${f.slice(0, 6).join(' ; ')}${f.length > 6 ? ` … (${f.length})` : ''}`);
      return res;
    };
    const dessin = () => pg.evaluate(() => { const o = document.querySelector('.mtabs [data-onglet="dessin"]'); if (o && o.checkVisibility()) o.click(); });
    if (!panne) {
      try {
        if (police) { await mettrePolice(pg, police); await pg.waitForTimeout(60); }
        await dessin();
        const vues = await pg.$$eval('#vues [data-vue]', (bs) => bs.map((z) => z.dataset.vue)), siennes = vues.length ? x.vues : [''];
        const ouvrirVue = async (v) => {
          if (v) await pg.evaluate((vv) => { const z = document.querySelector(`#vues [data-vue="${CSS.escape(vv)}"]`); if (z) z.click(); }, v);
          await pg.mouse.move(1, 1);
          await pg.waitForTimeout(80);
        };
        for (const v of siennes) {
          await ouvrirVue(v);
          const res = await juger('#stage', v);
          if (!prouve && format === temoin && res.some((r) => r.textes > 2)) { prouve = true; await preuvesDuJuge({ pg, juge, racine: '#stage', verif, dit }); await preuveDuPli({ pg, juge, verif, dit }); await preuveDuBord({ pg, juge, verif, dit }); await preuveDuPixel({ pg, juge, verif, dit }); }
        }
        if (!police && !BREF && (x === etats[0] || x === etats[etats.length - 1])) {
          const plein = (on) => pg.evaluate((on) => { const z = document.querySelector('[data-plein]'); if ((z.getAttribute('aria-pressed') === 'true') !== on) z.click(); }, on);
          const revoir = async (ou) => { for (const v of siennes) { await ouvrirVue(v); await juger('#stage', v, ou); } };
          if (await pg.$('[data-plein]')) { await plein(true); await calme(); await revoir('plein écran'); await plein(false); await calme(); }
          if (format === 'pc') { await poser(F, FENETRE_ETROITE); await revoir('fenêtre étroite'); await poser(F); }
        }
        for (const lieu of await ailleurs(pg)) {
          if (!await montrer(pg, lieu)) { fautes.push(`« ${lieu.id} » ne s'ouvre pas`); continue; }
          await pg.waitForTimeout(150);
          const cle = await pg.evaluate(([id, VIS]) => [...document.querySelectorAll(`#${CSS.escape(id)} svg`)].filter((s) => s.querySelector('text') && s.checkVisibility(VIS)).map((s) => s.outerHTML).join(''), [lieu.id, VIS]);
          if (cle && !vus.has(format + police + cle)) { vus.add(format + police + cle); await juger(`#${lieu.id}`, lieu.id); }
          if (lieu.fenetre) await pg.evaluate((id) => { const z = document.querySelector(`#${CSS.escape(id)} [data-fermer]`); if (z) z.click(); }, lieu.id);
        }
        await dessin();
        // (chaque vue où le moteur dessine un texte en montre un à l'écran)
        const muettes = vues.length ? x.vues.filter((v) => !vues_.has(v)) : [];
        if (muettes.length) fautes.push(`aucun dessin à l'écran : ${muettes.join(', ')}`);
        if (!police && x === etats[0] && x.vues.length) {
          const gestes = { clics: 0, zooms: 0 }, muets = [];
          for (const v of siennes) { await ouvrirVue(v); for (const m of await jouerGestes(pg, cdp, F, gestes)) muets.push(`${v || 'vue'} : ${m}`); }
          verif(`${dit} · ${x.nom} : une pièce cliquable de chaque sorte se touche où l'œil la voit et répond ; le zoom garde la composition`, !muets.length,
            muets.length ? muets.join(' | ').slice(0, 900) : `${gestes.clics} clics, ${gestes.zooms} zooms`);
        }
      } catch (e) { panne = String(e.message || e).slice(0, 300); }
      if (police) await mettrePolice(pg, '').catch(() => {});
    }
    fs.appendFileSync(path.join(OUT, 'dessins_etats.jsonl'), JSON.stringify({ module, format, police, etat: x.id, panne, ...(sien.x || VIDE()) }) + '\n');
    if (!x.vues.length) verif(`${dit} · ${x.nom} : ce module ne dessine aucun texte, rien à juger`, !panne && !n.vues, panne || `${n.vues} dessins à texte`);
    else {
      verif(`${dit} · ${x.nom} : aucun texte n'en touche un autre, n'est caché, ne sort du dessin${police ? '' : ', ne fait moins de 9 px'}`,
        !panne && !fautes.length && n.vues > 0, panne || (fautes.length ? fautes.join(' | ') : `${n.vues} vues, ${n.textes} textes`).slice(0, 1500));
    }
  }
}

// ---------------------------------------------------------------- une bibliothèque : chaque rubrique, chaque élément qui se choisit
async function jouerBibliotheque({ b, BASE, OUT, verif, page, format, temoin, compte }) {
  const { dit: nom_, ...contexte } = FORMATS[format], dit = (police) => `dessins · ${page} · ${nom_}${police ? ' · police de secours' : ''}`;
  const polices = !BREF && SECOURS.formats.includes(format) ? ['', SECOURS.police] : [''];
  const ctx = await b.newContext(contexte), pg = await ctx.newPage(), juge = await ctx.newPage(), erreurs = [];
  pg.on('pageerror', (e) => erreurs.push(e.message.slice(0, 200)));
  await pg.goto(`${BASE}/${page}`);
  const calme = async () => { await pg.waitForFunction(() => { const c = document.querySelector('#bib-corps'); return c && c.getAttribute('aria-busy') !== 'true' && document.querySelector('.bib-m.on'); }, null, { timeout: 180000 });
    await pg.waitForTimeout(80); };
  await calme();
  const ouvrirRubrique = async (r) => { await pg.evaluate((x) => document.querySelector(`.bib-m[data-rubrique="${x}"]`).click(), r); await calme(); };
  const cliquer = (s) => pg.evaluate(([s, VIS]) => { const z = [...document.querySelectorAll('#bib-corps [data-sel]')].find((x) => x.dataset.sel === s && x.checkVisibility(VIS));
    if (z) z.dispatchEvent(new MouseEvent('click', { bubbles: true, cancelable: true })); return !!z; }, [s, VIS]);
  const vus = new Set();
  let premier = format === temoin;
  for (const r of await pg.$$eval('.bib-m[data-rubrique]', (bs) => bs.map((x) => x.dataset.rubrique))) {
    const bilan = Object.fromEntries(polices.map((p) => [p, { fautes: [], scenes: 0, textes: 0 }]));
    const juger = async (nom) => {
      const cle = await pg.evaluate((VIS) => [...document.querySelectorAll('#bib-corps svg')].filter((s) => s.querySelector('text') && s.checkVisibility(VIS)).map((s) => s.outerHTML).join(''), VIS);
      if (!cle || vus.has(cle)) return;
      vus.add(cle);
      // (dans la police du site, puis dans celle de secours : la même page, le même dessin)
      for (const police of polices) {
        const t = bilan[police];
        if (police) { await mettrePolice(pg, police); await pg.waitForTimeout(60); }
        const res = await JD.jugerPage(pg, juge, { racine: '#bib-corps', tout: PHOTOS && !police,
          garder: async (sc, png, i) => fs.writeFileSync(path.join(OUT, `dessin_${page}_${nom.replace(/[^\w-]+/g, '_')}_${format}${police ? '_secours' : ''}_${sc.s}${i ? `_${i}` : ''}.png`), Buffer.from(png, 'base64')) });
        if (police) await mettrePolice(pg, '');
        ajouter(compte, `${page}|${format}${police ? '|secours' : ''}`, res);
        t.scenes += res.length; t.textes += res.reduce((s, x) => s + x.textes, 0);
        const f = direFautes(res, !!police);
        if (f.length) t.fautes.push(`${nom} : ${f.slice(0, 6).join(' ; ')}`);
        if (premier && !police && res.some((x) => x.textes > 2)) { premier = false; await preuvesDuJuge({ pg, juge, racine: '#bib-corps', verif, dit: dit('') }); }
      }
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
    for (const [police, { fautes, scenes, textes }] of Object.entries(bilan)) {
      if (!scenes) continue;
      verif(`${dit(police)} · ${r} : aucun texte n'en touche un autre, n'est caché, ne sort du dessin${police ? '' : ', ne fait moins de 9 px'}`, !fautes.length,
        (fautes.length ? fautes.join(' | ') : `${scenes} dessins, ${textes} textes`).slice(0, 1800));
    }
  }
  if (erreurs.length) verif(`${dit('')} : aucune erreur JavaScript`, false, erreurs.slice(0, 3).join(' | '));
  await ctx.close();
}

// ---------------------------------------------------------------- le bloc
async function jouer({ b, BASE, OUT, verif, ouvrir, pretEcran, semerBasePrix, cle = '' }) {
  // (la page d'un module absorbé — la prédalle — renvoie à celle qui la sert : ses dessins sont jugés là)
  const MODS = Object.fromEntries(Object.entries(registre()).filter(([, m]) => !m.vers)), compte = {};
  const modules = cle ? (MODS[cle] ? [cle] : []) : Object.keys(MODS);
  const pages = cle ? BIBLIOTHEQUES.filter((x) => x === cle) : BIBLIOTHEQUES;
  const temoinDe = (x, tous) => Object.keys(FORMATS)[tous.indexOf(x) % 3];          // le format où le juge fait ses preuves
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
      await jouerModule({ b, BASE, OUT, verif, ouvrir, pretEcran, semerBasePrix, module, page: MODS[module].page, etats, temoin: temoinDe(module, Object.keys(MODS)), compte });
    }
  } finally { if (passage === undefined) delete process.env.PASSAGE; else process.env.PASSAGE = passage; }
  for (const page of pages) {
    for (const format of Object.keys(FORMATS)) await jouerBibliotheque({ b, BASE, OUT, verif, page, format, temoin: temoinDe(page, BIBLIOTHEQUES), compte });
  }
  // le compte, une ligne par module et par format : le tableau de la mesure datée (docs/site/mesures/)
  for (const [k, t] of Object.entries(compte)) console.log(`..  compte dessins ${k.replace(/\|/g, ' · ')} : ${t.scenes} dessins, ${t.textes} textes — touchent ${t.touchent}, cachés ${t['caché']}, noyés ${t['noyé']}, hors ${t.hors}, moins de 9 px ${t.petit}, non lus ${t['non lu']}`);
  fs.appendFileSync(path.join(OUT, 'compte_dessins.jsonl'), Object.entries(compte).map(([k, t]) => JSON.stringify({ k, ...t })).join('\n') + '\n');
}

module.exports = { jouer, etatsDe, registre, FORMATS, SECOURS, BIBLIOTHEQUES };
