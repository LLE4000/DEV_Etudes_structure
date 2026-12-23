// LA VUE de l'éditeur « Section quelconque » (docs/site/BIBLIOTHEQUE_AUTRES.md, spec RS7 § 3 et § 11.2) : le zoom et le
// déplacement du dessin (viewBox), la vue entière, le recadrage sur une cote, la grille de points, les étiquettes à taille
// d'écran constante et les pastilles des cotes. Elle ne sait RIEN de la section : le moteur rend la scène en mm (z vers le
// haut, donc y SVG = −z), la boîte de la vue entière et les cotes (texte, point d'ancrage) ; ce fichier les pose.
//
//   creerVue({ zone, svg, pastilles, signal, surChangement }) → la vue (voir en bas)
//     zone          [data-sq-zone] : le cadre du dessin (ses dimensions à l'écran)
//     svg           svg[data-sq-dessin] : la scène (viewBox en mm, z retourné)
//     pastilles     [data-sq-pastilles] : le calque HTML des pastilles de cotes
//     surChangement (après chaque changement de vue : l'éditeur replace ses bulles)
//
// Unités : « modèle » = [y, z] en mm (z vers le haut) ; « utilisateur » = les unités du viewBox (x = y, y = −z) ;
// « écran » = px dans la zone. Aucune grandeur de la section n'est calculée ici (R3) : seulement des projections.

const MARGE = 0.08;              // vue entière : 8 % de marge autour de la boîte
const ZOOM_MIN = 0.2;            // de 0,2× …
const ZOOM_MAX = 200;            // … à 200× l'échelle de la vue entière
const PAS_GRILLE = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000];   // mm
const GRILLE_MIN_PX = 14;        // un pas de grille fait au moins 14 px à l'écran
const BORD_PX = 44;              // une cote recadrée reste à 44 px des bords
const BORD_AXE = 14;             // le nom d'un axe, à 14 px au moins du bord de la vue

export function creerVue({ zone, svg, pastilles, signal, surChangement = () => {} }) {
  let W = 1, H = 1;                       // la zone, en px
  let vb = { x: -100, y: -100, w: 200, h: 200 };
  let boite = [-100, 100, -100, 100];     // la boîte de la vue entière (modèle)
  let echelleEntiere = 1;                 // px par mm en vue entière
  let entiere = true;                     // la vue est-elle la vue entière (un redimensionnement la refait) ?
  let liste = [];                         // les pastilles posées : { el, ancre: [y, z] }

  const s = () => W / vb.w;               // px par unité (uniforme : le viewBox a le rapport de la zone)
  function mesurer() {
    const r = zone.getBoundingClientRect();
    W = Math.max(1, r.width);
    H = Math.max(1, r.height);
  }

  // ---------------------------------------------------------------- les conversions
  const versEcran = (y, z) => [(y - vb.x) * s(), (-z - vb.y) * s()];
  function versModele(clientX, clientY) {
    const r = zone.getBoundingClientRect();
    return [vb.x + (clientX - r.left) / s(), -(vb.y + (clientY - r.top) / s())];
  }
  function versClient(y, z) {
    const r = zone.getBoundingClientRect();
    const [x, yy] = versEcran(y, z);
    return [r.left + x, r.top + yy];
  }

  // ---------------------------------------------------------------- appliquer la vue
  function appliquer() {
    svg.setAttribute("viewBox", `${vb.x} ${vb.y} ${vb.w} ${vb.h}`);
    ajusterFixes(svg);
    grille();
    poserPastilles();
    surChangement();
  }
  // les textes et les points à taille d'écran constante : data-sq-ancre="x y" (unités utilisateur), data-sq-px (taille),
  // data-sq-dx, data-sq-dy (décalage en px)
  // (``k`` : unités utilisateur par px ; la loupe et l'encart, grossis, passent le leur)
  function ajusterFixes(racine, k = 1 / s()) {
    for (const el of racine.querySelectorAll("[data-sq-fixe]")) {
      let f = el._sqFixe;
      if (!f) {
        const [ax, ay] = (el.dataset.sqAncre || "0 0").split(" ").map(Number);
        f = el._sqFixe = { ax, ay, px: +el.dataset.sqPx || 12, dx: +el.dataset.sqDx || 0, dy: +el.dataset.sqDy || 0 };
      }
      if (el.tagName === "circle") {
        el.setAttribute("r", f.px * k);
      } else {
        el.setAttribute("font-size", f.px * k);
        el.setAttribute("x", f.ax + f.dx * k);
        el.setAttribute("y", f.ay + f.dy * k);
      }
    }
  }
  // le nom d'un axe (data-sq-glisse) reste dans la vue, le long de son axe, hors des pastilles (``boites``, px) : le moteur le pose pour le
  // cadre qu'il connaît, et le panneau des résultats, un zoom, un déplacement changent celui de l'écran — « y » et « z » sortaient du
  // dessin d'un caisson, « UPN 200 » mordait « y » au téléphone
  function nommerAxes(boites) {
    for (const el of svg.querySelectorAll("[data-sq-glisse]")) {
      const f = el._sqFixe, x = el.dataset.sqGlisse === "x", k = 1 / s();
      if (!f) continue;
      const [ex, ey] = [(f.ax - vb.x) * s() + f.dx, (f.ay - vb.y) * s()];                       // le centre du nom, en px
      const L = x ? W : H, borne = (v) => Math.min(Math.max(v, BORD_AXE), L - BORD_AXE);
      const libre = (v) => { const [a, b] = x ? [v, ey] : [ex, v]; return !boites.some((q) => Math.abs(q.x - a) < q.w / 2 + 7 && Math.abs(q.y - b) < q.h / 2 + 9); };
      const places = [borne(x ? ex : ey)];
      for (let d = 12; d < L; d += 12) places.push(borne(places[0] + d), borne(places[0] - d));
      const v = places.find(libre) ?? places[0];
      if (x) el.setAttribute("x", vb.x + v * k); else el.setAttribute("y", vb.y + (v + f.dy) * k);
    }
  }
  // la grille de points pâle, en fond de zone, calée sur les multiples du pas (mm)
  let pasGrille = 10;
  function grille() {
    const e = s();
    pasGrille = PAS_GRILLE.find((p) => p * e >= GRILLE_MIN_PX) || PAS_GRILLE[PAS_GRILLE.length - 1];
    const t = pasGrille * e;
    const [ox, oy] = versEcran(0, 0);
    zone.style.backgroundSize = `${t}px ${t}px`;
    zone.style.backgroundPosition = `${(ox % t) - t / 2}px ${(oy % t) - t / 2}px`;
  }

  // ---------------------------------------------------------------- vue entière, zoom, déplacement
  function cadrer(b) {
    const bw = Math.max(b[1] - b[0], 1e-6), bh = Math.max(b[3] - b[2], 1e-6);
    const e = Math.min(W / (bw * (1 + 2 * MARGE)), H / (bh * (1 + 2 * MARGE)));
    const cx = (b[0] + b[1]) / 2, cy = -(b[2] + b[3]) / 2;
    vb = { x: cx - W / e / 2, y: cy - H / e / 2, w: W / e, h: H / e };
    return e;
  }
  function vueEntiere() {
    mesurer();
    echelleEntiere = cadrer(boite);
    entiere = true;
    appliquer();
  }
  // la vue entière élargie à une boîte de plus (modèle) : l'explication d'un résultat, dont les étiquettes débordent la
  // matière ; elle reste « entière » (un redimensionnement la refait sans la boîte de plus)
  function vueEntiereAvec(b) {
    aJour();
    cadrer([Math.min(boite[0], b[0]), Math.max(boite[1], b[1]), Math.min(boite[2], b[2]), Math.max(boite[3], b[3])]);
    entiere = true;
    appliquer();
  }
  function poserBoite(b, refaire = false) {
    if (!Array.isArray(b) || b.length !== 4 || !b.every(Number.isFinite)) return;
    aJour();
    boite = b.slice();
    const ancienne = echelleEntiere;
    const vbAvant = { ...vb };
    echelleEntiere = cadrer(boite);
    if (refaire || entiere) { entiere = true; appliquer(); return; }
    vb = vbAvant;                          // la vue reste où elle est ; seule l'échelle de référence suit
    if (!ancienne) entiere = true;
    appliquer();
  }
  function zoomer(f, clientX, clientY) {
    aJour();
    const e0 = s();
    const e1 = Math.min(Math.max(e0 * f, echelleEntiere * ZOOM_MIN), echelleEntiere * ZOOM_MAX);
    const r = zone.getBoundingClientRect();
    const px = (clientX ?? r.left + W / 2) - r.left, py = (clientY ?? r.top + H / 2) - r.top;
    const ux = vb.x + px / e0, uy = vb.y + py / e0;       // le point sous le pointeur ne bouge pas
    vb = { x: ux - px / e1, y: uy - py / e1, w: W / e1, h: H / e1 };
    entiere = false;
    appliquer();
  }
  // la vue s'élargit autour de la section, autant de tous côtés (une pose : la place libre où poser la pièce neuve, au-
  // dessus comme à côté) : un carré centré sur la boîte, de côté k × son plus grand côté
  function elargir(k) {
    aJour();
    const cy = (boite[0] + boite[1]) / 2, cz = (boite[2] + boite[3]) / 2;
    const r = k * Math.max(boite[1] - boite[0], boite[3] - boite[2], 1e-6) / 2;
    cadrer([cy - r, cy + r, cz - r, cz + r]);
    entiere = false;
    appliquer();
  }
  function deplacer(dx, dy) {
    aJour();
    vb.x -= dx / s();
    vb.y -= dy / s();
    entiere = false;
    appliquer();
  }
  // la zone a changé de taille (pavé ouvert, feuille, rotation) : la vue entière se refait ; une autre vue garde son
  // échelle et son centre
  function redimensionner() {
    const [cx, cy, e] = [vb.x + vb.w / 2, vb.y + vb.h / 2, s()];
    mesurer();
    if (entiere) { echelleEntiere = cadrer(boite); appliquer(); return; }
    echelleEntiere = Math.min(W / ((boite[1] - boite[0]) * (1 + 2 * MARGE) || 1), H / ((boite[3] - boite[2]) * (1 + 2 * MARGE) || 1));
    vb = { x: cx - W / e / 2, y: cy - H / e / 2, w: W / e, h: H / e };
    appliquer();
  }
  // la zone a pu changer de taille sans que l'observateur ait encore parlé (il passe après la mise en page : le pavé
  // vient de s'ouvrir ou de se fermer) : on s'y remet AVANT de zoomer ou de décaler, sinon le zoom part d'un viewBox
  // d'une autre hauteur et la vue glisse
  function aJour() {
    const r = zone.getBoundingClientRect();
    if (Math.abs(Math.max(1, r.width) - W) > 0.5 || Math.abs(Math.max(1, r.height) - H) > 0.5) redimensionner();
  }
  // garder un point (modèle) visible : à BORD_PX des bords au moins, sinon la vue se décale pour le mettre aux 2/5
  function garderVisible(y, z) {
    aJour();
    const [x, yy] = versEcran(y, z);
    if (x >= BORD_PX && x <= W - BORD_PX && yy >= BORD_PX && yy <= H - BORD_PX) return false;
    const cx = Math.min(Math.max(x, BORD_PX), W - BORD_PX), cy = Math.min(Math.max(yy, BORD_PX), H - BORD_PX);
    const vise = [x < BORD_PX || x > W - BORD_PX ? W / 2 : cx, yy < BORD_PX || yy > H - BORD_PX ? H * 0.4 : cy];
    vb.x += (x - vise[0]) / s();
    vb.y += (yy - vise[1]) / s();
    entiere = false;
    appliquer();
    return true;
  }

  // ---------------------------------------------------------------- les pastilles des cotes
  // posees : [{ cle, sorte, texte, ancre: [y, z], actif, active, objet }] — un bouton par cote, réutilisé d'un calcul à
  // l'autre (le focus clavier y reste)
  function pastillesPoser(posees) {
    const vus = new Set();
    const anciens = new Map([...pastilles.querySelectorAll("[data-sq-cote]")].map((b) => [b.dataset.sqCote, b]));
    liste = [];
    for (const c of posees) {
      let b = anciens.get(c.cle);
      if (!b) {
        b = document.createElement("button");
        b.type = "button";
        b.className = "sq-pastille";
        b.dataset.sqCote = c.cle;
        b.setAttribute("role", "button");
      }
      b.dataset.sqSorte = c.sorte || "";
      // (le bouton porte la cible du doigt, 44 px ; la pastille visible est son enfant)
      let v = b.firstElementChild;
      if (!v) { v = document.createElement("span"); v.className = "sq-p"; b.append(v); }
      if (v.textContent !== c.texte) v.textContent = c.texte;
      b.setAttribute("aria-label", `${c.titre || "Cote"} : ${c.texte}`);
      b.toggleAttribute("data-sq-actif", !!c.actif);
      b.toggleAttribute("data-sq-active", !!c.active);
      b.toggleAttribute("data-sq-sel", !!c.sel);
      vus.add(c.cle);
      liste.push({ el: b, ancre: c.ancre });
      pastilles.append(b);
    }
    for (const [cle, b] of anciens) if (!vus.has(cle)) b.remove();
    poserPastilles();
  }
  function poserPastilles() {
    const posees = [];
    for (const { el, ancre } of liste) {
      const [x, y] = versEcran(ancre[0], ancre[1]);
      const dehors = x < -40 || y < -20 || x > W + 40 || y > H + 20;
      el.hidden = dehors;
      if (dehors) continue;
      el.style.transform = `translate(${Math.round(x)}px, ${Math.round(y)}px) translate(-50%, -50%)`;
      posees.push({ el, x, y });
    }
    // aucune pastille sur une autre : une pastille qui en chevauche une déjà posée se déplace (dessous, puis dessus, puis
    // de côté) ; elle reste entière dans la zone (elle glisse le long du bord plutôt que d'en sortir)
    const boites = [];
    const dans = (x, y, w, h) => [Math.min(Math.max(x, w / 2 + 4), W - w / 2 - 4), Math.min(Math.max(y, h / 2 + 4), H - h / 2 - 4)];
    const gene = (x, y, w, h) => boites.find((q) => Math.abs(q.x - x) < (q.w + w) / 2 + 3 && Math.abs(q.y - y) < (q.h + h) / 2 + 3);
    // (une pastille ne se pose pas non plus sur la matière : son centre hors du remplissage de path[data-sq-matiere])
    const mat = svg.querySelector("path[data-sq-matiere]");
    const surMatiere = (x, y) => { try { return !!mat && mat.isPointInFill(new DOMPoint(vb.x + x / s(), vb.y + y / s())); } catch (e) { return false; } };
    for (const p of posees) {
      // (la pastille VUE, pas sa cible de 44 px : deux cibles peuvent se toucher, le doigt va à la pastille vue la plus
      // proche — sections_editeur.js, pastilleProche)
      const v = p.el.firstElementChild || p.el;
      const w = v.offsetWidth, h = v.offsetHeight;
      const [x0, y0] = dans(p.x, p.y, w, h);
      // la place d'ancrage d'abord ; sinon dessous, dessus, à droite, à gauche d'elle, puis plus loin : la première libre
      const pas = [[0, 0]];
      for (const k of [1, 2, 3]) pas.push([0, k * (h + 3)], [0, -k * (h + 3)], [k * (w / 2 + 6), 0], [-k * (w / 2 + 6), 0]);
      // (une zone basse — le pavé ouvert — n'a plus de place dessus ni dessous : les diagonales)
      for (const k of [1, 2]) pas.push([k * (w / 2 + 6), k * (h + 3)], [-k * (w / 2 + 6), k * (h + 3)], [k * (w / 2 + 6), -k * (h + 3)], [-k * (w / 2 + 6), -k * (h + 3)]);
      const places = pas.map(([dx, dy]) => dans(x0 + dx, y0 + dy, w, h));
      const libre = places.find(([a, b]) => !gene(a, b, w, h) && !surMatiere(a, b)) || places.find(([a, b]) => !gene(a, b, w, h)) || places[0];
      const [x, y] = libre;
      if (y !== p.y || x !== p.x) p.el.style.transform = `translate(${Math.round(x)}px, ${Math.round(y)}px) translate(-50%, -50%)`;
      boites.push({ x, y, w, h });
    }
    nommerAxes(boites);
  }

  // ---------------------------------------------------------------- la taille de la zone suit
  const taille = new ResizeObserver(() => { if (!signal.aborted) redimensionner(); });
  taille.observe(zone);
  signal.addEventListener("abort", () => taille.disconnect(), { once: true });
  // (la hauteur visible se lit avec visualViewport, jamais avec innerHeight seul : spec § 2.5)
  if (window.visualViewport) window.visualViewport.addEventListener("resize", () => redimensionner(), { signal });

  mesurer();
  return {
    versEcran, versModele, versClient,
    pxParMm: s,
    echelleEntiere: () => echelleEntiere,
    pasGrille: () => pasGrille,
    taille: () => ({ W, H }),
    estEntiere: () => entiere,
    boite: () => boite.slice(),
    vueEntiere, vueEntiereAvec, poserBoite, zoomer, elargir, deplacer, garderVisible, appliquer, ajusterFixes,
    pastilles: pastillesPoser,
    // la fenêtre visible du dessin, en unités utilisateur (le calque d'aperçu y borne ses traits « infinis »)
    fenetre: () => ({ ...vb }),
  };
}
