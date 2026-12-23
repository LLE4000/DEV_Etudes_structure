// Maquette « garde-corps : proposition » — les captures.
//
// Chaque scène écrite par maquette.py (colonne des données, feuille du dessin, colonne des résultats) est posée dans
// la VRAIE page du site, servie en local, puis photographiée : l'écran proposé garde ainsi la barre, les marges, la
// charte et les polices du site. La scène « actuel » est la page telle qu'elle est aujourd'hui, sans rien poser.
//
//   python3 site/web/outils/serveur_local.py 8770        (depuis la racine du dépôt)
//   node site/maquettes/garde_corps/captures.js <dossier des scènes> <dossier des captures> [scène…]
//
// Pour chaque capture : la page entière, ses trois zones (gauche, dessin, droite) et un fichier .json des positions
// des repères (les éléments marqués data-pin), que planches.js lit pour poser ses numéros.
const { chromium } = require('playwright');
const fs = require('fs');
const path = require('path');

const ADRESSE = process.env.GC_ADRESSE || 'http://127.0.0.1:8770/garde-corps?nom=Essai&chantier=Essai';
const ECHELLE = Number(process.env.GC_ECHELLE || 3);     // 3 : une planche peut agrandir un morceau d'écran une fois et demie sans flou
const FORMATS = { pc: [1440, 900], tablette_paysage: [1180, 820], tablette_portrait: [820, 1180] };
const [, , dossierScenes, dossierSortie, ...choix] = process.argv;
if (!dossierScenes || !dossierSortie) { console.error('usage : node captures.js <scènes> <sortie> [scène…]'); process.exit(2); }
fs.mkdirSync(dossierSortie, { recursive: true });
const css = fs.readFileSync(path.join(__dirname, 'maquette.css'), 'utf8');

async function ouvrir(nav, format) {
  const [width, height] = FORMATS[format];
  const ctx = await nav.newContext({ viewport: { width, height }, deviceScaleFactor: ECHELLE, bypassCSP: true });
  const page = await ctx.newPage();
  const erreurs = [];
  page.on('pageerror', e => erreurs.push(String(e)));
  await page.goto(ADRESSE);
  await page.waitForFunction(() => document.body.getAttribute('data-ecran') === 'pret' && !document.querySelector('.calcule.on'), null, { timeout: 180000 });
  return { ctx, page, erreurs };
}

async function photographier(page, base) {
  await page.evaluate(() => document.fonts.ready);
  await page.waitForTimeout(150);
  await page.screenshot({ path: base + '.png' });
  const zones = await page.evaluate(() => {
    const r = s => { const e = document.querySelector(s); if (!e) return null; const b = e.getBoundingClientRect(); return { x: b.x, y: b.y, w: b.width, h: b.height }; };
    const union = (a, b) => (!a ? b : !b ? a : { x: Math.min(a.x, b.x), y: Math.min(a.y, b.y), w: Math.max(a.x + a.w, b.x + b.w) - Math.min(a.x, b.x), h: Math.max(a.y + a.h, b.y + b.h) - Math.min(a.y, b.y) });
    const pins = {};
    document.querySelectorAll('[data-pin]').forEach(e => { const b = e.getBoundingClientRect(); if (b.width || b.height) pins[e.getAttribute('data-pin')] = { x: b.x, y: b.y, w: b.width, h: b.height }; });
    const noms = { vues: '#vues', entete: '.view.on .stitle', feuille: '.view.on .draw.dessin', verdict0: '#resultat .verdict', blocs: '#resultat .et-blocs', tete: 'header.top',
      // la page d'aujourd'hui : ce que les planches « avant » montrent du doigt
      'a-type': '#donnees [data-sec="gc"] .row.full', 'a-charges': '#donnees [data-sec="ch"]', 'a-prof': '#resultat .el .prof', 'a-el': '#resultat .el',
      'a-dessin': '.view.on .draw.dessin svg', 'a-categorie': '#donnees [data-sec="ch"] .row.full', 'a-qh': '#donnees [data-sec="ch"] .field.locked' };
    for (const k in noms) { const z = r(noms[k]); if (z && !pins[k]) pins[k] = z; }
    return { gauche: r('.panel.left'), droite: r('.panel.right'), dessin: union(r('.ctool'), r('#stage')), page: { x: 0, y: 0, w: innerWidth, h: innerHeight }, pins,
             deborde: [...document.querySelectorAll('#donnees .sec.open .rows, #resultat .pbody')].map(e => [e.id || e.className, e.scrollHeight - e.clientHeight]) };
  });
  for (const z of ['gauche', 'dessin', 'droite']) {
    const c = zones[z];
    if (c && c.w > 0 && c.h > 0) await page.screenshot({ path: `${base}_${z}.png`, clip: { x: c.x, y: c.y, width: c.w, height: c.h } });
  }
  fs.writeFileSync(base + '.json', JSON.stringify(zones));
  return zones;
}

(async () => {
  const nav = await chromium.launch();
  const index = JSON.parse(fs.readFileSync(path.join(dossierScenes, 'index.json'), 'utf8'));
  const actuels = [{ nom: 'actuel', formats: ['pc'] }, { nom: 'actuel_charges', formats: ['pc'], ouvrir: 'ch' }];
  const liste = [...actuels, ...index].filter(s => !choix.length || choix.includes(s.nom));
  for (const s of liste) {
    const scene = s.nom.startsWith('actuel') ? null : JSON.parse(fs.readFileSync(path.join(dossierScenes, s.nom + '.json'), 'utf8'));
    for (const format of s.formats) {
      const { ctx, page, erreurs } = await ouvrir(nav, format);
      if (scene) {
        await page.addStyleTag({ content: css });
        await page.evaluate(({ donnees, resultat, vues, entete, feuille }) => {
          (document.querySelector('#donnees .et-arbre') || document.querySelector('#donnees')).innerHTML = donnees;
          document.querySelector('#resultat').innerHTML = resultat;
          document.querySelector('#vues').innerHTML = vues;
          const vue = document.querySelector('.view.on');
          vue.querySelector('.stitle').innerHTML = entete;
          vue.querySelector('.draw.dessin').innerHTML = feuille;
        }, { donnees: scene.donnees, resultat: scene.resultat, vues: scene.vues, entete: scene.entete, feuille: scene.feuilles[format] });
      }
      if (s.ouvrir) {                                    // la page d'aujourd'hui, une autre rubrique ouverte (un vrai clic)
        await page.click(`#donnees [data-sec="${s.ouvrir}"] .sechd`);
        await page.waitForTimeout(400);
      }
      const z = await photographier(page, path.join(dossierSortie, `${s.nom}_${format}`));
      const trop = z.deborde.filter(d => d[1] > 1).map(d => `${d[0]} +${d[1]} px`);
      console.log(`${s.nom} ${format} : ${Object.keys(z.pins).length} repères` + (trop.length ? ` · défile : ${trop.join(', ')}` : '') + (erreurs.length ? ` · ERREURS ${erreurs.join(' | ')}` : ''));
      await ctx.close();
    }
  }
  await nav.close();
})();
