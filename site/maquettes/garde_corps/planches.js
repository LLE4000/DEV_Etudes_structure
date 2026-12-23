// Maquette « garde-corps : proposition » — les planches.
//
// Une planche = un titre, un ou plusieurs morceaux d'écran pris dans les captures (captures.js), des repères numérotés
// posés sur les éléments de la page (leurs positions sont lues dans le .json de chaque capture, jamais mesurées à la
// main) et une légende. Aucun chiffre n'est écrit ici à la main sans venir d'une capture : les textes disent ce que
// l'image montre.
//
//   node site/maquettes/garde_corps/planches.js <dossier des captures> <dossier des planches> [numéro…]
const { chromium } = require('playwright');
const fs = require('fs');
const path = require('path');

const [, , dossierCaptures, dossierSortie, ...choix] = process.argv;
if (!dossierCaptures || !dossierSortie) { console.error('usage : node planches.js <captures> <sortie> [numéro…]'); process.exit(2); }
fs.mkdirSync(dossierSortie, { recursive: true });

const lues = {};
const capture = nom => lues[nom] || (lues[nom] = JSON.parse(fs.readFileSync(path.join(dossierCaptures, nom + '.json'), 'utf8')));
const union = (a, b) => ({ x: Math.min(a.x, b.x), y: Math.min(a.y, b.y), w: Math.max(a.x + a.w, b.x + b.w) - Math.min(a.x, b.x), h: Math.max(a.y + a.h, b.y + b.h) - Math.min(a.y, b.y) });

function zoneDe(c, z) {
  if (typeof z === 'string') {
    const r = c[z] || c.pins[z];
    if (!r) throw new Error('zone inconnue : ' + z);
    return { ...r };
  }
  if (z.de) {
    let r = { ...c.pins[z.de] };
    if (!c.pins[z.de]) throw new Error('repère inconnu : ' + z.de);
    if (z.a) { if (!c.pins[z.a]) throw new Error('repère inconnu : ' + z.a); r = union(r, c.pins[z.a]); }
    if (z.jusqua) {                                   // du haut de « de » au bas de « jusqua » (une rubrique ouverte, coupée sous une ligne)
      const f = c.pins[z.jusqua];
      if (!f) throw new Error('repère inconnu : ' + z.jusqua);
      r.h = f.y + f.h - r.y;
    }
    if (z.colonne) { r.x = c[z.colonne].x; r.w = c[z.colonne].w; }
    const [h, d, b, g] = [z.haut || 0, z.droite || 0, z.bas || 0, z.gauche || 0];
    return { x: r.x - g, y: r.y - h, w: r.w + g + d, h: r.h + h + b };
  }
  return { ...z };
}

const ANCRES = { no: [0, 0], n: [.5, 0], ne: [1, 0], e: [1, .5], se: [1, 1], s: [.5, 1], so: [0, 1], o: [0, .5], c: [.5, .5] };

function figure(f) {
  const c = capture(f.capture);
  const r = zoneDe(c, f.zone || 'page');
  const z = f.z || 1;
  const W = r.w * z, H = r.h * z;
  let h = `<div class="fig" style="width:${W.toFixed(1)}px;height:${H.toFixed(1)}px">`
    + `<img src="file://${path.resolve(dossierCaptures, f.capture + '.png')}" style="left:${(-r.x * z).toFixed(1)}px;top:${(-r.y * z).toFixed(1)}px;width:${(c.page.w * z).toFixed(1)}px">`;
  for (const p of f.pins || []) {
    let x, y;
    if (p.sur) {
      const t = c.pins[p.sur] || c[p.sur];
      if (!t) throw new Error(`${f.capture} : repère inconnu ${p.sur}`);
      const [ax, ay] = ANCRES[p.pos || 'no'];
      x = t.x + ax * t.w + (p.dx || 0); y = t.y + ay * t.h + (p.dy || 0);
      if (p.cadre) {
        const m = 5;
        h += `<div class="cadre" style="left:${((t.x - r.x - m) * z).toFixed(1)}px;top:${((t.y - r.y - m) * z).toFixed(1)}px;width:${((t.w + 2 * m) * z).toFixed(1)}px;height:${((t.h + 2 * m) * z).toFixed(1)}px"></div>`;
      }
    } else { x = p.x; y = p.y; }
    const px = Math.min(W - 16, Math.max(16, (x - r.x) * z)), py = Math.min(H - 16, Math.max(16, (y - r.y) * z));
    h += `<span class="pin" style="left:${px.toFixed(1)}px;top:${py.toFixed(1)}px">${p.n}</span>`;
  }
  return (f.titre ? `<div class="bt">${f.titre}</div>` : '') + h + '</div>';
}

// les espaces insécables de la typographie française (« », : ; ? ! %), hors balises
const fr = t => t.replace(/« /g, '«\u00a0').replace(/ »/g, '\u00a0»').replace(/ ([:;?!%])/g, '\u00a0$1').replace(/(\d) (mm|kN|m)\b/g, '$1\u00a0$2');

const legende = (items, cols) => `<ol class="leg" style="${cols ? `columns:${cols};column-gap:36px` : ''}">`
  + items.map(([n, gras, texte]) => `<li><span class="pin">${n}</span><p><b>${fr(gras)}</b> ${fr(texte)}</p></li>`).join('') + '</ol>';

function bloc(b) {
  if (b.capture) return `<div class="bl">${figure(b)}</div>`;
  // une pile de captures garde leur largeur ; une pile qui porte du texte prend la place qui reste
  if (b.pile) return `<div class="bl pile" style="${b.largeur ? `width:${b.largeur}px` : (b.pile.every(x => x.capture) ? 'flex:none' : 'flex:1')}">${b.pile.map(bloc).join('')}</div>`;
  if (b.legende) return `<div class="bl" style="${b.largeur ? `width:${b.largeur}px` : 'flex:1'}">${legende(b.legende, b.colonnes)}</div>`;
  if (b.etape) return `<div class="bl etape" style="${b.largeur ? `width:${b.largeur}px` : 'flex:1'}"><span class="num">${b.etape}</span><h2>${fr(b.titre)}</h2><p>${fr(b.texte)}</p></div>`;
  if (b.texte) return `<div class="bl note${b.tranche ? ' tranche' : ''}" style="${b.largeur ? `width:${b.largeur}px` : 'flex:1'}">${b.titre ? `<h3>${fr(b.titre)}</h3>` : ''}<p>${fr(b.texte)}</p></div>`;
  throw new Error('bloc inconnu');
}

const CSS = `
*{box-sizing:border-box}
body{margin:0;background:#F1F3F7;font-family:"Inter",sans-serif;color:#0D1525;-webkit-font-smoothing:antialiased}
.pl{padding:34px 40px 26px}
.sur{display:flex;justify-content:space-between;font:700 12.5px/1 "Inter";letter-spacing:.12em;text-transform:uppercase;color:#C2410C}
.sur.avant{color:#5B6577}
.sur span:last-child{color:#8B95A7;letter-spacing:.06em}
h1{margin:9px 0 7px;font:750 31px/1.15 "Inter";letter-spacing:-.015em}
.sous{max-width:1060px;margin:0;font:400 16.5px/1.45 "Inter";color:#4A5568}
.rg{display:flex;gap:28px;align-items:flex-start;margin-top:24px}
.rg.centre{align-items:center}
.bl{min-width:0}
.bl.pile{display:flex;flex-direction:column;gap:20px}
.fig{position:relative;overflow:hidden;flex:none;border-radius:10px;background:#fff;box-shadow:0 0 0 1px rgba(13,21,37,.08),0 10px 28px rgba(13,21,37,.12)}
.fig img{position:absolute;max-width:none}
.pin{position:absolute;width:28px;height:28px;margin:-14px 0 0 -14px;border-radius:50%;background:#C2410C;color:#fff;font:750 14.5px/28px "Inter";text-align:center;
  box-shadow:0 0 0 2.5px #fff,0 2px 7px rgba(0,0,0,.4)}
.cadre{position:absolute;border:2px solid #C2410C;border-radius:9px;box-shadow:0 0 0 2px rgba(255,255,255,.75)}
.bt{margin:0 0 9px;font:700 12.5px/1 "Inter";letter-spacing:.09em;text-transform:uppercase;color:#4A5568}
.leg{margin:0;padding:0;list-style:none}
.leg li{display:grid;grid-template-columns:28px minmax(0,1fr);gap:12px;margin:0 0 14px;break-inside:avoid}
.leg .pin{position:static;margin:1px 0 0;box-shadow:none}
.leg p{margin:0;font:400 15.5px/1.47 "Inter";color:#2B3444}
.leg b,.note b,.etape b{font-weight:700;color:#0D1525}
.note h3{margin:0 0 6px;font:700 16.5px/1.3 "Inter"}
.note p{margin:0;font:400 15.5px/1.47 "Inter";color:#2B3444}
.note.tranche{padding:13px 16px 14px;border-left:3px solid #C2410C;border-radius:0 9px 9px 0;background:#FFF4EA}
.note.tranche h3{font-size:15.5px;color:#9A3412}
.etape .num{display:inline-block;height:26px;padding:0 11px;border-radius:13px;background:#0D1525;color:#fff;font:700 12.5px/26px "Inter";letter-spacing:.06em;text-transform:uppercase}
.etape h2{margin:11px 0 7px;font:750 21px/1.2 "Inter";letter-spacing:-.01em}
.etape p{margin:0;font:400 15.5px/1.5 "Inter";color:#2B3444}
.sep{height:1px;margin-top:24px;background:#DDE1E8}
.pied{display:flex;justify-content:space-between;gap:24px;margin-top:22px;padding-top:12px;border-top:1px solid #DDE1E8;font:400 12.5px/1.4 "Inter";color:#7A8496}
sub{font-size:.72em;line-height:0}
`;

const MAQUETTE = 'Maquette : dessins et chiffres calculés par le moteur du dépôt, posés dans la page du site. Rien de ceci n\'est encore en ligne.';
const qh = 'q<sub>h</sub>', qv = 'q<sub>v</sub>', Qr = 'Q<sub>r</sub>', ex = 'e<sub>x</sub>';
const PIECE = { haut: 70, bas: 8 };

const PLANCHES = [
  { n: 1, fichier: '01_aujourdhui', largeur: 1520, sur: 'L\'écran actuel', avant: true,
    titre: 'Aujourd\'hui : ce qui gêne',
    sous: 'Le module tel qu\'il est en ligne, sur le garde-corps par défaut : barreaudage droit de 3,60 m, catégorie A.',
    rangees: [
      [{ capture: 'actuel_pc', zone: 'page', z: 1, pins: [
        { n: 1, sur: 'a-type', pos: 'o', dx: -19, cadre: true }, { n: 2, sur: 'a-prof', pos: 'o', dx: -19, cadre: true }, { n: 3, sur: 'a-el', pos: 'o', dx: -14, dy: 15 },
        { n: 4, x: 600, y: 296 }, { n: 5, sur: 'vues', pos: 'o', dx: -8 }] }],
      [{ capture: 'actuel_charges_pc', zone: { de: 'a-charges', colonne: 'gauche', haut: 4, bas: 4 }, z: 1.25, titre: 'La rubrique Charges, ouverte', pins: [
        { n: 6, sur: 'a-categorie', pos: 'ne', dx: -4, dy: -14, cadre: true }, { n: 7, sur: 'a-qh', pos: 'o', dx: -19, cadre: true }] },
       { colonnes: 2, legende: [
        [1, 'Le type est une liste de texte.', 'On ne voit ni ce qu\'on choisit, ni ce que les autres types changent.'],
        [2, 'Les sections se choisissent dans la colonne des résultats.', 'La plus légère qui tient n\'est dite qu\'au survol de l\'étoile, ou dans la liste une fois ouverte.'],
        [3, 'Un seul critère par pièce,', 'le plus défavorable. Pour le montant on lit la flèche ; la flexion n\'est visible que dans la fenêtre de calcul.'],
        [4, 'Le dessin mêle tout :', 'géométrie, charges, noms et taux, avec des symboles bruts (« q_h », « h_bas »). Les efforts ne sont dessinés que pour la fixation : ni le montant, ni la main courante, ni un barreau n\'ont leur schéma de calcul.'],
        [5, 'Six vues à choisir à la main,', 'sans lien avec ce qu\'on est en train de saisir.'],
        [6, 'L\'usage est une liste déroulante :', 'il faut l\'ouvrir pour comparer les catégories.'],
        [7, `${qh} est verrouillée.`, 'Pour saisir sa propre charge, il faut d\'abord choisir « valeur libre » dans la liste. L\'origine des valeurs est dans les infobulles.']] }],
    ], pied: 'Captures du site, sans retouche.' },

  { n: 2, fichier: '02_proposition_ecran', largeur: 1520, sur: 'Proposition',
    titre: 'On définit, on voit, on vérifie',
    sous: 'Le même garde-corps, la même page. La rubrique ouverte à gauche choisit la pièce : le dessin la montre, la colonne de droite la détaille.',
    rangees: [
      [{ capture: 'montant_pc', zone: 'page', z: 1, pins: [
        { n: 1, sur: 'rub-mo', pos: 'no', dx: -9, dy: 8 }, { n: 2, sur: 'sug-montant', pos: 'e', dx: 13, cadre: true }, { n: 3, x: 586, y: 200 }, { n: 4, x: 612, y: 487 },
        { n: 5, sur: 'el-montant', pos: 'o', dx: -15, cadre: true }, { n: 6, sur: 'vues', pos: 'e', dx: 10 }] }],
      [{ colonnes: 3, legende: [
        [1, 'Une rubrique par pièce.', 'Huit rubriques dans l\'ordre où l\'on conçoit : le garde-corps, ses travées, ses charges, puis le montant, la main courante, le remplissage, la fixation. Repliée, chacune se résume sur sa ligne.'],
        [2, 'La section se choisit ici,', 'plus dans les résultats. Dessous, la plus légère qui tient et son taux : un clic l\'applique.'],
        [3, 'L\'élévation ne porte que la géométrie.', 'Les pièces de la rubrique ouverte sont en bleu ; celle qui est vérifiée, le montant M2, en plus fort.'],
        [4, 'Un seul détail sous l\'élévation, celui de la rubrique.', 'Ici le schéma de calcul du montant : la charge en tête, la déformée et sa flèche, le moment au pied, la section et le sens de la flexion.'],
        [5, 'La pièce choisie se déplie, critère par critère :', 'flexion, cisaillement, flèche. Celui qui gouverne est en gras. Les autres pièces restent sur une ligne.'],
        [6, 'Le détail suit la rubrique ;', 'cette barre permet aussi de le choisir à la main.']] }],
    ], pied: MAQUETTE },

  { n: 3, fichier: '03_choisir_le_garde_corps', largeur: 1242, sur: 'Proposition',
    titre: 'Choisir le garde-corps',
    sous: 'Rubrique 1 ouverte : le type et la forme se choisissent en images, et le dessin donne la coupe A-A.',
    rangees: [
      [{ largeur: 454, pile: [
        { capture: 'garde_corps_pc', zone: { de: 'rub-gc', colonne: 'gauche', haut: 44, bas: 6 }, z: 1.3353, pins: [
          { n: 1, sur: 'types', pos: 'ne', dx: -12, dy: 8, cadre: true }, { n: 2, sur: 'formes', pos: 'ne', dx: -12, dy: 8, cadre: true }] },
        { legende: [
          [1, 'Le type en images :', 'les cinq types du moteur. Sous les vignettes, la phrase du moteur dit ce que le type choisi contient.'],
          [2, 'La forme, vue de dessus :', 'droit, en L, en U. La hauteur et la pente restent des champs.'],
          [3, 'L\'élévation', 'porte le repère de la coupe ; les cotes qui sont des données (H, L) sont en bleu.'],
          [4, 'La coupe A-A nomme chaque pièce une seule fois,', `avec sa section. Les charges sont à leur place : ${qh} et ${qv} sur la main courante, ${Qr} sur le remplissage.`]] }] },
       { capture: 'garde_corps_pc', zone: 'dessin', z: 1, pins: [{ n: 3, x: 706, y: 196 }, { n: 4, x: 934, y: 547 }] }],
    ], pied: MAQUETTE },

  { n: 4, fichier: '04_charges', largeur: 1410, sur: 'Proposition',
    titre: 'Les charges : la norme, ou la main',
    sous: 'Rubrique 3 ouverte. À gauche, la valeur de la norme ; au milieu, la même rubrique après une saisie à la main ; dessous, le dessin des quatre cas.',
    rangees: [
      [{ capture: 'charges_pc', zone: { de: 'rub-ch', colonne: 'gauche', bas: 4 }, z: 1.25, titre: 'Valeur de la norme', pins: [
        { n: 1, sur: 'usages', pos: 'se', dx: -12, dy: -12, cadre: true }, { n: 2, sur: 'ch-Qr', pos: 'ne', dx: -16, dy: -19 }] },
       { capture: 'charges_manuel_pc', zone: { de: 'rub-ch', colonne: 'gauche', bas: 4 }, z: 1.25, titre: 'Valeur saisie à la main', pins: [
        { n: 3, sur: 'ch-qh', pos: 'ne', dx: -16, dy: -19, cadre: true }] },
       { pile: [
        { legende: [
          [1, 'L\'usage en pastilles,', `chacune avec sa charge ${qh}. Dessous, la source telle que le moteur l'écrit aujourd'hui dans l'infobulle : valeur recommandée de l'EN 1991-1-1, que l'annexe belge peut changer.`],
          [2, 'Chaque charge dit d\'où vient sa valeur :', 'la norme, ou l\'usage du bureau.'],
          [3, 'On tape sa propre valeur dans le champ :', 'elle passe en « manuel », et la flèche ramène la valeur de la norme. Aujourd\'hui, il faut d\'abord choisir « valeur libre » dans la liste.']] },
        // les valeurs de la fiche : docs/acier/GARDE_CORPS_PROPOSITION.md (« Les charges ») ; les taux : le moteur, q_h = 0,5 puis 1,0 kN/m
        { tranche: true, titre: 'À trancher avant d\'écrire cette rubrique',
          texte: 'Les pastilles portent les valeurs du module : celles que l\'Eurocode recommande. La fiche de Buildwise sur l\'annexe belge donne <b>1,0 kN/m en B et en C1</b>, <b>5,0 en C5</b>, et une charge ponctuelle en tête que le module laisse en option, à 0 kN. Avec 1,0 kN/m, le montant de ce garde-corps passe de 64 % à 127 %. La NBN B 03-004 n\'a pas été lue : à confirmer sur son texte.' }] }],
      [{ capture: 'charges_manuel_pc', zone: { de: 'detail', bas: 4 }, z: 1.5, titre: 'Le détail du dessin quand la rubrique Charges est ouverte', pins: [{ n: 4, sur: 'detail', pos: 'no', dx: 292, dy: 17 }] },
       { legende: [
        [4, 'Les quatre cas, chacun seul :', 'où la charge agit, la pièce la plus sollicitée et son taux. La charge saisie à la main est marquée.']] }],
    ], pied: MAQUETTE },

  { n: 5, fichier: '05_piece_par_piece', largeur: 1340, sur: 'Proposition',
    titre: 'Pièce par pièce',
    sous: 'À chaque rubrique son détail : le schéma de calcul de la pièce au centre, et à droite ses critères, toujours dans le même ordre.',
    rangees: [
      [{ capture: 'montant_pc', zone: { de: 'detail', bas: 4 }, z: 1.25, titre: '4 · Montant' },
       { pile: [{ capture: 'montant_pc', zone: 'el-montant', z: 1.25, titre: 'Dans les résultats' },
                { texte: `Console encastrée au pied, la charge en tête : ${qh} × la largeur que le montant reprend. La flexion et la flèche se lisent ensemble.` }] }],
      [{ capture: 'main_courante_pc', zone: { de: 'detail', bas: 4 }, z: 1.25, titre: '5 · Main courante' },
       { pile: [{ capture: 'main_courante_pc', zone: 'el-lisse', z: 1.25, titre: 'Dans les résultats' },
                { texte: `Poutre sur deux appuis entre deux montants (ou continue : le choix est dans la rubrique). La section montre le sens de ${qh} et de ${qv}, et le module qui travaille sous chacune.` }] }],
      [{ capture: 'barreaux_pc', zone: { de: 'detail', bas: 4 }, z: 1.25, titre: '6 · Remplissage : un barreau' },
       { pile: [{ capture: 'barreaux_pc', zone: 'el-barreau', z: 1.25, titre: 'Dans les résultats' },
                { texte: `Barre articulée entre la lisse basse et la main courante, sous la charge ponctuelle ${Qr} à mi-portée. Le plat est aussi vérifié au déversement, qui gouverne ici.` }] }],
      [{ capture: 'fixation_pc', zone: { de: 'detail', bas: 4 }, z: 1.25, titre: '7 · Fixation' },
       { pile: [{ capture: 'fixation_pc', zone: { de: 'el-soudure', a: 'el-platine' }, z: 1.25, titre: 'Dans les résultats' },
                { texte: 'Le pied du montant, de côté : l\'effort tranchant V, le moment M, la traction Z dans les ancrages tendus et le bras de levier z. À côté, la platine en plan avec ses entraxes : les deux vues d\'aujourd\'hui, Fixation et Platine, n\'en font plus qu\'une.' }] }],
    ], pied: MAQUETTE },

  { n: 6, fichier: '06_ce_qui_tiendrait', largeur: 1380, sur: 'Proposition',
    titre: 'Quand ça ne tient pas : ce qui tiendrait',
    sous: 'Exemple : l\'usage passe en catégorie D, 1,0 kN/m. Le rouge dit où agir ; la rubrique concernée propose la valeur qui tient, à côté du champ qu\'elle changerait.',
    rangees: [
      [{ capture: 'nc_montant_pc', zone: { de: 'rub-ch', a: 'rub-fx', colonne: 'gauche', bas: 2 }, z: 1.25, pins: [{ n: 1, sur: 'sug-montant', pos: 'e', dx: 13, cadre: true }] },
       { capture: 'nc_montant_pc', zone: { de: 'verdict', a: 'bloc-1', colonne: 'droite', bas: 6 }, z: 1.25 },
       { etape: 'Étape 1', titre: 'Le rouge dit où agir',
         texte: 'Le montant (127 %), la soudure (119 %) et les ancrages (116 %) ne tiennent pas. Leurs rubriques passent en rouge à gauche, comme leurs lignes à droite.<br><br><b>La rubrique Montant propose la section la plus légère qui tient :</b> RHS 60×40×2,5 (froid), à 86 %.' }],
      [{ capture: 'nc_fixation_pc', zone: { de: 'rub-fx', jusqua: 'sug-ancrage', colonne: 'gauche', bas: 40 }, z: 1.25, pins: [{ n: 2, sur: 'sug-ancrage', pos: 'e', dx: 13, cadre: true }] },
       { pile: [{ capture: 'nc_fixation_pc', zone: { de: 'verdict', colonne: 'droite', bas: 4 }, z: 1.25 },
                { capture: 'nc_fixation_pc', zone: { de: 'bloc-1', colonne: 'droite', haut: 4, bas: 6 }, z: 1.25 }] },
       { etape: 'Étape 2', titre: 'Un clic, et ce qui reste se voit',
         texte: `La section appliquée, le montant tient (86 %) et la soudure aussi (76 %). Restent les ancrages, à 105 %.<br><br><b>La rubrique Fixation propose, sous le champ concerné, l'entraxe qui les fait tenir :</b> ${ex}\u00a0=\u00a0110\u00a0mm.` }],
      [{ capture: 'nc_fin_pc', zone: { de: 'rub-fx', jusqua: 'fixations', colonne: 'gauche', bas: 210 }, z: 1.25 },
       { pile: [{ capture: 'nc_fin_pc', zone: { de: 'verdict', colonne: 'droite', bas: 4 }, z: 1.25 },
                { capture: 'nc_fin_pc', zone: { de: 'bloc-1', colonne: 'droite', haut: 4, bas: 6 }, z: 1.25 }] },
       { etape: 'Étape 3', titre: 'Tout tient',
         texte: `Avec ${ex}\u00a0=\u00a0110\u00a0mm, les ancrages passent à 97 % : conforme, en vert foncé parce que la marge est faible.<br><br>La proposition du montant existe déjà dans le moteur (c'est l'étoile d'aujourd'hui). Celle de la fixation est nouvelle : ici, le moteur essaie les entraxes de 10 en 10 mm.` }],
    ], pied: MAQUETTE },

  { n: 7, fichier: '07_tablette', largeur: 1260, sur: 'Proposition',
    titre: 'Sur tablette',
    sous: 'La proposition dans les deux formats de tablette du site, sans rien changer à leur disposition.',
    rangees: [
      [{ capture: 'montant_tablette_paysage', zone: 'page', z: 1, titre: 'Paysage · 1 180 × 820', pins: [{ n: 1, sur: 'rub-mo', pos: 'no', dx: -8, dy: 22 }, { n: 3, sur: 'detail', pos: 'no', dx: 330, dy: 22 }] }],
      [{ capture: 'montant_tablette_portrait', zone: 'page', z: 0.86, titre: 'Portrait · 820 × 1 180', pins: [{ n: 2, sur: 'rub-mo', pos: 'no', dx: -10, dy: 22 }] },
       { legende: [
        [1, 'En paysage :', 'les données à gauche, les résultats dessous, le dessin à droite. C\'est la disposition actuelle du site.'],
        [2, 'En portrait :', 'le dessin sur toute la largeur, les données et les résultats côte à côte dessous.'],
        [3, 'Le dessin se recalcule à la taille de sa feuille :', 'l\'élévation au-dessus, le détail dessous, les mêmes textes à la même taille.']] }],
    ], pied: MAQUETTE },

  { n: 8, fichier: '08_dessin_avant_apres', largeur: 1380, sur: 'Proposition',
    titre: 'Le dessin : avant, après',
    sous: 'La même place dans la page, le même garde-corps.',
    rangees: [
      [{ capture: 'actuel_pc', zone: 'dessin', z: 0.94, titre: 'Aujourd\'hui', pins: [{ n: 1, x: 600, y: 296 }, { n: 2, x: 496, y: 592 }, { n: 3, x: 456, y: 681 }] },
       { capture: 'montant_pc', zone: 'dessin', z: 0.94, titre: 'Proposition', pins: [{ n: 4, x: 586, y: 200 }, { n: 5, x: 628, y: 483 }, { n: 6, x: 478, y: 290 }] }],
      [{ colonnes: 2, legende: [
        [1, 'Tout sur une vue :', 'la géométrie, les charges, les noms des montants et un taux se superposent.'],
        [2, 'Des symboles bruts :', '« q_h », « e_b », « h_bas », « H = 1100 ».'],
        [3, 'Les charges sont redites sous le dessin,', 'en toutes lettres et en rouge.'],
        [4, 'L\'élévation ne porte que la géométrie ;', 'la pièce choisie est en couleur, les autres en gris.'],
        [5, 'Les charges et les efforts sont dans le détail,', 'sur un schéma de calcul : la charge, la déformée, le moment, la section.'],
        [6, 'Les cotes qui sont des données sont en bleu', '(H, L) : ce sont elles qu\'on modifierait d\'un clic sur le dessin.']] }],
    ], pied: 'À gauche : capture du site, sans retouche. À droite : maquette, dessin calculé par le moteur du dépôt.' },
];

(async () => {
  const nav = await chromium.launch();
  const total = PLANCHES.length;
  for (const p of PLANCHES) {
    if (choix.length && !choix.includes(String(p.n))) continue;
    const html = `<!doctype html><html lang="fr"><head><meta charset="utf-8"><style>${CSS}</style></head><body><div class="pl" style="width:${p.largeur}px">`
      + `<div class="sur${p.avant ? ' avant' : ''}"><span>Garde-corps · ${p.sur}</span><span>${p.n} / ${total}</span></div><h1>${fr(p.titre)}</h1><p class="sous">${fr(p.sous)}</p>`
      + p.rangees.map(r => `<div class="rg">${r.map(bloc).join('')}</div>`).join('')
      + `<div class="pied"><span>${p.pied}</span></div></div></body></html>`;
    const fichier = path.join(dossierSortie, p.fichier + '.html');
    fs.writeFileSync(fichier, html);
    const page = await nav.newPage({ viewport: { width: p.largeur, height: 800 }, deviceScaleFactor: 2 });
    await page.goto('file://' + path.resolve(fichier));
    await page.evaluate(() => document.fonts.ready);
    const boite = await page.evaluate(() => { const r = document.querySelector('.pl').getBoundingClientRect(); return { w: Math.ceil(r.width), h: Math.ceil(r.height), large: document.documentElement.scrollWidth }; });
    await page.screenshot({ path: path.join(dossierSortie, p.fichier + '.png'), fullPage: true, clip: { x: 0, y: 0, width: boite.w, height: boite.h } });
    console.log(`${p.fichier}.png : ${boite.w} × ${boite.h}` + (boite.large > boite.w + 1 ? ` · DÉBORDE (${boite.large})` : ''));
    await page.close();
    fs.unlinkSync(fichier);
  }
  await nav.close();
})();
