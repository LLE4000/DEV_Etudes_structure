// L'APERÇU des gestes de l'éditeur « Section quelconque » (spec RS7 § 3, § 6) : le trait de coupe rouge, la chute
// hachurée (découpe par clipPath), les fantômes d'une répétition, la pièce qui suit le doigt, le repère de l'accroche et
// son nom, la loupe, l'encart grossi d'une fibre, le contour en cours. Tout se dessine dans g[data-sq-apercu] (unités du
// viewBox : x = y, y = −z) et n'est que PROJECTION D'AFFICHAGE : des copies de la scène du moteur, des transformations,
// des découpes. Aucun nombre de la section n'est calculé ici (R3).
//
//   creerApercu({ svg, calque, vue, loupe, zone }) → l'aperçu (voir en bas)

const NS = "http://www.w3.org/2000/svg";
const LOUPE_PX = 140;            // le disque de la loupe
const LOUPE_AU_DESSUS = 110;     // son centre, au-dessus du doigt (le bas du disque à 40 px du doigt)
const HACHURE_PX = 7;            // l'écart des hachures de la chute, à l'écran
// les repères des accroches (spec § 7.3) : ◇ quadrant, ⊕ centre, △ milieu, × intersection, ┼ axe et médiatrice
const REPERES = {
  quadrant: (r) => `M0 ${-r}L${r} 0L0 ${r}L${-r} 0Z`,
  centre: (r) => `M${-r} 0a${r} ${r} 0 1 0 ${2 * r} 0a${r} ${r} 0 1 0 ${-2 * r} 0M${-r * 1.5} 0H${r * 1.5}M0 ${-r * 1.5}V${r * 1.5}`,
  milieu: (r) => `M0 ${-r}L${r * 0.95} ${r * 0.7}H${-r * 0.95}Z`,
  intersection: (r) => `M${-r} ${-r}L${r} ${r}M${r} ${-r}L${-r} ${r}`,
  axe: (r) => `M${-r * 1.3} 0H${r * 1.3}M0 ${-r * 1.3}V${r * 1.3}`,
  extremite: (r) => `M${-r} ${-r}H${r}V${r}H${-r}Z`,
};
REPERES.mediatrice = REPERES.axe;
REPERES.alignement = REPERES.axe;
REPERES.bord = REPERES.milieu;
REPERES.grille = (r) => `M${-r * 0.5} 0H${r * 0.5}M0 ${-r * 0.5}V${r * 0.5}`;

const u = (p) => [p[0], -p[1]];                     // modèle → unités utilisateur
const f = (x) => (Math.round(x * 1e4) / 1e4).toString();

export function creerApercu({ svg, calque, vue, loupe, zone }) {
  const couches = {};
  function couche(nom) {
    let g = couches[nom];
    if (!g || !g.isConnected) {
      g = document.createElementNS(NS, "g");
      g.dataset.sqCouche = nom;
      calque.append(g);
      couches[nom] = g;
    }
    return g;
  }
  function el(tag, attrs, parent) {
    const e = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) if (v !== null && v !== undefined) e.setAttribute(k, v);
    parent.append(e);
    return e;
  }
  const vider = (nom) => { if (couches[nom]) couches[nom].replaceChildren(); };
  const k = () => 1 / vue.pxParMm();                 // unités utilisateur par px
  // un trait « infini » : borné à trois fois la fenêtre visible
  function prolonger(p, q) {
    const fe = vue.fenetre();
    const L = 3 * Math.hypot(fe.w, fe.h);
    let dy = q[0] - p[0], dz = q[1] - p[1];
    const n = Math.hypot(dy, dz) || 1;
    dy /= n; dz /= n;
    return [[p[0] - L * dy, p[1] - L * dz], [q[0] + L * dy, q[1] + L * dz]];
  }

  // ---------------------------------------------------------------- le trait de coupe
  function trait(p, q, { valide = false } = {}) {
    vider("trait");
    const g = couche("trait");
    const [a, b] = prolonger(p, q);
    el("line", { class: "sq-a-trait" + (valide ? " sq-a-trait-pose" : ""), "data-sq-trait": "", x1: f(a[0]), y1: f(-a[1]), x2: f(b[0]), y2: f(-b[1]) }, g);
    for (const x of [p, q]) {
      el("circle", { class: "sq-a-bout", "data-sq-fixe": "", "data-sq-ancre": `${f(x[0])} ${f(-x[1])}`, "data-sq-px": 6, cx: f(x[0]), cy: f(-x[1]), r: 6 * k() }, g);
    }
  }
  // la chute : la matière des pièces visées, du côté enlevé — le demi-plan, découpé par la matière AVANT la coupe
  // (cheminMatiere) et par les pièces visées (chemins), hachuré en rouge
  function chute(p, angle, enleve, chemins, cheminMatiere) {
    vider("chute");
    const g = couche("chute");
    const a = angle * Math.PI / 180;
    const dir = [Math.cos(a), Math.sin(a)];
    const s = enleve === "gauche" ? 1 : -1;
    const nrm = [-dir[1] * s, dir[0] * s];
    const fe = vue.fenetre();
    const L = 4 * Math.hypot(fe.w, fe.h);
    const pts = [[p[0] - L * dir[0], p[1] - L * dir[1]], [p[0] + L * dir[0], p[1] + L * dir[1]]];
    pts.push([pts[1][0] + L * nrm[0], pts[1][1] + L * nrm[1]], [pts[0][0] + L * nrm[0], pts[0][1] + L * nrm[1]]);
    const d = "M" + pts.map((x) => `${f(x[0])} ${f(-x[1])}`).join("L") + "Z";
    const defs = el("defs", {}, g);
    const cm = el("clipPath", { id: "sq-clip-matiere" }, defs);
    if (cheminMatiere) el("path", { d: cheminMatiere, "clip-rule": "evenodd" }, cm);
    const cc = el("clipPath", { id: "sq-clip-cibles" }, defs);
    for (const c of chemins) el("path", { d: c, "clip-rule": "evenodd" }, cc);
    const h = el("g", { "clip-path": cheminMatiere ? "url(#sq-clip-matiere)" : null }, g);
    el("path", { class: "sq-a-chute-f", d, "clip-path": "url(#sq-clip-cibles)" }, h);
    el("path", { class: "sq-a-chute", "data-sq-chute": "", d, "clip-path": "url(#sq-clip-cibles)" }, h);
    hachures();
  }
  // le pas des hachures suit le zoom (une rayure tous les HACHURE_PX à l'écran)
  function hachures() {
    const pat = svg.querySelector("#sq-hachures");
    if (!pat) return;
    const t = HACHURE_PX * k();
    pat.setAttribute("width", t);
    pat.setAttribute("height", t);
    const l = pat.querySelector("line");
    if (l) { l.setAttribute("y2", t); l.setAttribute("stroke-width", 1.3 * k()); }
  }

  // ---------------------------------------------------------------- copies : fantômes, pièce posée, groupes déplacés
  function copier(sources, parent, transform, attrs = {}) {
    const g = el("g", { transform, ...attrs }, parent);
    for (const s of sources) {
      const c = s.cloneNode(true);
      for (const x of [c, ...c.querySelectorAll("[data-sq-objet], [id]")]) { x.removeAttribute("data-sq-objet"); x.removeAttribute("id"); }
      g.append(c);
    }
    return g;
  }
  // fantômes : sources (les groupes de l'original), tf : [{ rotation, centre } | { translation }] pour les copies 1…n−1
  function fantomes(sources, tfs) {
    vider("fantomes");
    const g = couche("fantomes");
    tfs.forEach((t, i) => copier(sources, g, transformation(t), { class: "sq-fantome", "data-sq-fantome": String(i + 1) }));
  }
  function transformation(t) {
    if (t.rotation !== undefined) return `rotate(${f(-t.rotation)} ${f(t.centre[0])} ${f(-t.centre[1])})`;
    if (t.miroir) return `translate(${f(2 * t.miroir[0])} 0) scale(-1 1)`;   // symétrie d'axe vertical y = y0
    const [dy, dz] = t.translation || [0, 0];
    return `translate(${f(dy)} ${f(-dz)})`;
  }
  // déplacer, tourner les groupes RÉELS de la scène (le temps du geste ; la réponse du moteur les refait)
  function transformer(groupes, t) { for (const g of groupes) g.setAttribute("transform", transformation(t)); }
  function remettre(groupes) { for (const g of groupes) g.removeAttribute("transform"); }
  // la pièce qui suit le doigt (Ajouter, Copier)
  let pose = null;
  function poser(sources, t) {
    if (!pose || !pose.isConnected) { vider("pose"); pose = copier(sources, couche("pose"), "", { class: "sq-a-pose" }); }
    pose.setAttribute("transform", transformation(t));
  }
  function finPose() { vider("pose"); pose = null; }

  // ---------------------------------------------------------------- l'accroche active, l'alignement
  function repere(parent, p, type, echelle) {
    const r = 6 * echelle;
    return el("path", { class: "sq-a-rep", d: (REPERES[type] || REPERES.grille)(r), transform: `translate(${f(p[0])} ${f(-p[1])})` }, parent);
  }
  function accroche(a, { alignements = [] } = {}) {
    vider("accroche");
    if (!a) return;
    const g = couche("accroche");
    for (const [p, q] of alignements) el("line", { class: "sq-a-align", x1: f(p[0]), y1: f(-p[1]), x2: f(q[0]), y2: f(-q[1]) }, g);
    const m = el("g", { "data-sq-accroche": "", "data-sq-type": a.type || "grille" }, g);
    repere(m, a.point, a.type, k());
    if (a.nom) {
      el("text", { class: "sq-et sq-a-nom", "data-sq-fixe": "", "data-sq-ancre": `${f(a.point[0])} ${f(-a.point[1])}`, "data-sq-px": 12,
        "data-sq-dx": 10, "data-sq-dy": -10, "text-anchor": "start" }, m).textContent = a.nom;
    }
    vue.ajusterFixes(g);
  }

  // ---------------------------------------------------------------- le rectangle (Enlever, glissé) et le contour
  function rectangle(p, q) {
    vider("rect");
    if (!p) return;
    el("rect", { class: "sq-a-rect", x: f(Math.min(p[0], q[0])), y: f(-Math.max(p[1], q[1])), width: f(Math.abs(q[0] - p[0])), height: f(Math.abs(q[1] - p[1])) }, couche("rect"));
  }
  function contour(points, curseur) {
    vider("contour");
    if (!points.length) return;
    const g = couche("contour");
    const tous = curseur ? [...points, curseur] : points;
    el("polyline", { class: "sq-a-contour", points: tous.map((x) => `${f(x[0])},${f(-x[1])}`).join(" ") }, g);
    points.forEach((x, i) => el("circle", { class: "sq-a-sommet" + (i === 0 ? " sq-a-premier" : ""), "data-sq-fixe": "", "data-sq-ancre": `${f(x[0])} ${f(-x[1])}`,
      "data-sq-px": i === 0 ? 7 : 4.5, cx: f(x[0]), cy: f(-x[1]), r: 4 }, g));
    vue.ajusterFixes(g);
  }

  // ---------------------------------------------------------------- tourner : le pivot et la poignée
  function pivot(c, poignee) {
    vider("pivot");
    if (!c) return;
    const g = couche("pivot");
    el("line", { class: "sq-a-bras", x1: f(c[0]), y1: f(-c[1]), x2: f(poignee[0]), y2: f(-poignee[1]) }, g);
    el("circle", { class: "sq-a-pivot", "data-sq-pivot": "", "data-sq-fixe": "", "data-sq-ancre": `${f(c[0])} ${f(-c[1])}`, "data-sq-px": 9, cx: f(c[0]), cy: f(-c[1]), r: 9 }, g);
    el("circle", { class: "sq-a-poignee", "data-sq-poignee": "", "data-sq-fixe": "", "data-sq-ancre": `${f(poignee[0])} ${f(-poignee[1])}`, "data-sq-px": 11,
      cx: f(poignee[0]), cy: f(-poignee[1]), r: 11 }, g);
    vue.ajusterFixes(g);
  }

  // ---------------------------------------------------------------- cintrer une arête de contour
  // arcs : [{ cle, a, b, milieu }] (mm, nommés par le moteur : rdm/section_cotes, « <id>:R<j> ») — une poignée au milieu de
  // chaque arête (le cercle visible, et un disque transparent de 22 px pour le doigt)
  function cintres(arcs) {
    vider("cintre");
    if (!arcs || !arcs.length) return;
    const g = couche("cintre");
    for (const x of arcs) {
      const m = x.milieu, anc = `${f(m[0])} ${f(-m[1])}`;
      el("circle", { class: "sq-a-cintre-prise", "data-sq-cintre": x.cle, "data-sq-fixe": "", "data-sq-ancre": anc, "data-sq-px": 22, cx: f(m[0]), cy: f(-m[1]), r: 22 }, g);
      el("circle", { class: "sq-a-cintre", "data-sq-cintre": x.cle, "data-sq-fixe": "", "data-sq-ancre": anc, "data-sq-px": 7, cx: f(m[0]), cy: f(-m[1]), r: 7 }, g);
    }
    vue.ajusterFixes(g);
  }
  // l'arête tirée : une courbe qui passe par le point tiré en son milieu (projection d'affichage : le moteur tracera
  // l'arc exact au relâcher)
  function cintre(a, p, b) {
    vider("cintrage");
    if (!a) return;
    const q = [2 * p[0] - (a[0] + b[0]) / 2, 2 * p[1] - (a[1] + b[1]) / 2];
    el("path", { class: "sq-a-cintrage", d: `M${f(a[0])} ${f(-a[1])}Q${f(q[0])} ${f(-q[1])} ${f(b[0])} ${f(-b[1])}` }, couche("cintrage"));
  }

  // ---------------------------------------------------------------- la loupe (doigt)
  const loupeSvg = loupe.querySelector("svg"), loupeNom = loupe.querySelector(".sq-loupe-n");
  let loupeCopie = false;
  function montrerLoupe(clientX, clientY, centre, a, grossissement) {
    const zr = zone.getBoundingClientRect();
    if (!loupeCopie) {
      // une copie de la scène et de l'aperçu (sans la loupe elle-même), redessinée à chaque apparition
      loupeSvg.innerHTML = svg.querySelector("[data-sq-scene]").outerHTML + calque.outerHTML.replace(/data-sq-apercu/g, "data-sq-apercu-loupe");
      loupeSvg.querySelectorAll("[data-sq-objet]").forEach((x) => x.removeAttribute("data-sq-objet"));
      loupeSvg.querySelectorAll("[data-sq-scene]").forEach((x) => x.removeAttribute("data-sq-scene"));
      loupeSvg.querySelectorAll("[data-sq-accroche], [data-sq-trait], [data-sq-chute], [data-sq-fantome], [data-sq-expl], [data-sq-numero], [data-sq-cote-trait]")
        .forEach((x) => { for (const n of ["data-sq-accroche", "data-sq-trait", "data-sq-chute", "data-sq-fantome", "data-sq-expl", "data-sq-numero", "data-sq-cote-trait"]) x.removeAttribute(n); });
      loupeCopie = true;
    }
    const kL = 1 / (vue.pxParMm() * grossissement);
    const cote = LOUPE_PX * kL;
    loupeSvg.setAttribute("viewBox", `${f(centre[0] - cote / 2)} ${f(-centre[1] - cote / 2)} ${f(cote)} ${f(cote)}`);
    vue.ajusterFixes(loupeSvg, kL);
    let rep = loupeSvg.querySelector(".sq-loupe-rep");
    if (rep) rep.remove();
    rep = el("g", { class: "sq-loupe-rep" }, loupeSvg);
    if (a) repere(rep, a.point, a.type, kL);
    el("path", { class: "sq-loupe-mire", d: `M${f(centre[0] - 14 * kL)} ${f(-centre[1])}H${f(centre[0] + 14 * kL)}M${f(centre[0])} ${f(-centre[1] - 14 * kL)}V${f(-centre[1] + 14 * kL)}` }, rep);
    loupeNom.textContent = a && a.nom ? a.nom : "";
    // au-dessus du doigt ; sur le côté s'il est près du haut
    let x = clientX - zr.left, y = clientY - zr.top - LOUPE_AU_DESSUS;
    if (y - LOUPE_PX / 2 < 4) { y = clientY - zr.top; x = clientX - zr.left + (clientX - zr.left > zr.width / 2 ? -1 : 1) * LOUPE_AU_DESSUS; }
    x = Math.min(Math.max(x, LOUPE_PX / 2 + 4), zr.width - LOUPE_PX / 2 - 4);
    loupe.style.transform = `translate(${Math.round(x - LOUPE_PX / 2)}px, ${Math.round(y - LOUPE_PX / 2)}px)`;
    loupe.dataset.sqGrossissement = String(Math.round(grossissement * 10) / 10);
    loupe.hidden = false;
  }
  function cacherLoupe() { loupe.hidden = true; loupeCopie = false; loupeSvg.replaceChildren(); }

  // ---------------------------------------------------------------- l'encart grossi (une fibre qui a bougé de peu)
  // boite : l'élément HTML de l'encart ; centre, autre : les deux points (unités utilisateur) dont l'écart est trop petit
  function encart(boite, centre, autre, grossissementMax = 400) {
    const svgE = boite.querySelector("svg");
    svgE.innerHTML = svg.querySelector("[data-sq-scene]").outerHTML;
    svgE.querySelectorAll("[data-sq-objet], [data-sq-scene], [data-sq-expl], [data-sq-fibre], [data-sq-fibre-origine], [data-sq-v], [data-sq-encart]")
      .forEach((x) => { for (const n of ["data-sq-objet", "data-sq-scene", "data-sq-expl", "data-sq-fibre", "data-sq-fibre-origine", "data-sq-v", "data-sq-encart"]) x.removeAttribute(n); });
    const ecart = Math.hypot(autre[0] - centre[0], autre[1] - centre[1]) || 1;
    const bw = boite.clientWidth || 160, bh = boite.clientHeight || 120;
    const g = Math.min(grossissementMax, Math.max(2, (bh * 0.45) / (ecart * vue.pxParMm())));
    const kE = 1 / (vue.pxParMm() * g);
    const cx = (centre[0] + autre[0]) / 2, cy = (centre[1] + autre[1]) / 2;
    svgE.setAttribute("viewBox", `${f(cx - bw * kE / 2)} ${f(cy - bh * kE / 2)} ${f(bw * kE)} ${f(bh * kE)}`);
    vue.ajusterFixes(svgE, kE);
    boite.dataset.sqGrossissement = String(Math.round(g));
    return Math.round(g);
  }

  return {
    vider: (nom) => { if (nom) vider(nom); else { for (const n of Object.keys(couches)) vider(n); pose = null; } },
    trait, chute, hachures, fantomes, transformer, remettre, poser, finPose, accroche, rectangle, contour, pivot, cintres, cintre,
    montrerLoupe, cacherLoupe, loupeOuverte: () => !loupe.hidden, encart,
    // la vue a changé : les traits « infinis » et les repères se refont au prochain geste ; les hachures, tout de suite
    surVue: () => { hachures(); vue.ajusterFixes(calque); },
  };
}
