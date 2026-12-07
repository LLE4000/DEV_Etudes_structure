// LES GESTES de l'éditeur « Section quelconque » (spec RS7 § 5 et § 7) : toucher, glisser, pincer, appui immobile
// (la loupe), molette, double toucher ; le choix de l'accroche la plus proche parmi celles que le moteur NOMME ; les
// objets sous le doigt (« Lequel ? »). Ce fichier classe les gestes et projette le pointeur ; l'éditeur décide de ce
// qu'ils font. Aucun nombre de la section n'est calculé ici (R3) : choisir parmi des points nommés, projeter le pointeur
// sur une droite nommée, arrondir à la grille.
//
//   cablerGestes({ zone, vue, signal, rappels }) → { annuler(), enCours() }
//     rappels.debut(info, ev)   un glisser commence : rend { glisser(info, ev), fin(info, ev), annuler() } ou null
//                               (null : le glisser déplace la vue)
//     rappels.toucher(info, ev) un toucher bref (ou le relâcher d'une loupe)
//     rappels.survol(info, ev)  la souris bouge sans bouton
//     rappels.loupe(info, ev)   l'appui immobile du doigt (250 ms) : rend vrai si la loupe s'ouvre
//     rappels.loupeTout(info)   à l'appui : vrai si la loupe s'ouvre tout de suite (une paroi trop mince sous le doigt)
//     rappels.double(info, ev)  double toucher ou double clic sur le fond
//     rappels.pince()           deux doigts : le geste en cours est abandonné
//   info = { x, y (client), modele: [y, z], type ("mouse" | "touch" | "pen"), cible (l'élément touché), loupe, maj }
//
//   accrocherPoint(brut, accroches, { tolMm, pas, sans, priorites }) → { point, accroche, candidats, alignements }
//   objetsSous(zone, x, y, rayon) → [{ objet, copie, role, distance }]
import { accrocher, AIMANT } from "./plan.js";

// les tolérances (spec § 7.2) : à la souris, 9 px — COPIE NOMMÉE de TOLERANCE_PX de js/plan.js, qui ne l'exporte pas ;
// au doigt, 24 px (à régler sur un vrai téléphone, spec § 18)
export const TOLERANCE_SOURIS = 9;
export const TOLERANCE_DOIGT = 24;
export const SEUIL_GLISSER = 6;          // px : au-delà, un toucher devient un glisser
export const APPUI_LOUPE_MS = 250;       // immobile ce temps : la loupe
export const DOUBLE_MS = 350;            // deux touchers aussi rapprochés : un double toucher
// le clic de compatibilité qui suit un toucher est avalé ce temps — COPIE NOMMÉE de CLIC_AVALE_MS de js/plan.js
export const CLIC_AVALE_MS = 500;
// deux objets à moins de AIMANT px du doigt : « Lequel ? » (la valeur de js/plan.js, source unique)
export const PROCHES_PX = AIMANT;
// l'ordre des accroches quand plusieurs sont à portée (spec § 7.1)
// (la médiatrice passe avant l'axe qu'elle peut recouvrir : elle porte un LIEN, l'axe non)
export const PRIORITES = ["centre", "extremite", "milieu", "quadrant", "intersection", "mediatrice", "axe", "pose", "alignement", "bord", "grille"];

const RANG = Object.fromEntries(PRIORITES.map((t, i) => [t, i]));

// ------------------------------------------------------------------ l'accroche
// brut : le point du pointeur [y, z] (mm) ; accroches : { points: [{type, point, nom…}], droites: [{type, point,
// direction, nom…}] } (du moteur) ; tolMm : la tolérance en mm (tolérance px / échelle) ; pas : la grille (mm) ;
// sans : vrai pour la grille seule (Maj enfoncée). Les points d'abord (par priorité, puis distance), puis les droites
// (projection), puis l'alignement horizontal ou vertical sur un point connu, puis la grille.
export function accrocherPoint(brut, accroches, { tolMm = 1, pas = 0, sans = false, exclure = null } = {}) {
  const grille = () => [accrocher(brut[0], { pas }), accrocher(brut[1], { pas })];
  if (sans || !accroches) return { point: grille(), accroche: { type: "grille", point: grille(), nom: "" }, candidats: [], alignements: [] };
  const candidats = [];
  for (const a of accroches.points || []) {
    if (exclure && exclure(a)) continue;
    const d = Math.hypot(a.point[0] - brut[0], a.point[1] - brut[1]);
    if (d <= tolMm) candidats.push({ ...a, distance: d });
  }
  for (const l of accroches.droites || []) {
    if (exclure && exclure(l)) continue;
    const [px, pz] = l.point, [dx, dz] = l.direction;
    const n = Math.hypot(dx, dz) || 1;
    const t = ((brut[0] - px) * dx + (brut[1] - pz) * dz) / (n * n);
    const q = [px + t * dx, pz + t * dz];
    const d = Math.hypot(q[0] - brut[0], q[1] - brut[1]);
    // le long d'une droite parallèle à un axe (les axes y et z, une médiatrice), la coordonnée libre suit la grille : un
    // sommet posé « sur l'axe y, vers −50 » tombe à (−50 ; 0), pas à (−49,969 ; 0) (vu le 07/12/2026, P13)
    if (pas && Math.abs(dz) < 1e-12 * n) q[0] = accrocher(q[0], { pas });
    else if (pas && Math.abs(dx) < 1e-12 * n) q[1] = accrocher(q[1], { pas });
    if (d <= tolMm) candidats.push({ ...l, point: q, distance: d, droite: l });
  }
  // l'intersection de deux droites à portée (l'axe et la médiatrice) l'emporte sur chacune
  const droites = candidats.filter((c) => c.droite);
  for (let i = 0; i < droites.length; i++) {
    for (let j = i + 1; j < droites.length; j++) {
      const a = droites[i].droite, b = droites[j].droite;
      const det = a.direction[0] * b.direction[1] - a.direction[1] * b.direction[0];
      if (Math.abs(det) < 1e-12) continue;
      const t = ((b.point[0] - a.point[0]) * b.direction[1] - (b.point[1] - a.point[1]) * b.direction[0]) / det;
      const q = [a.point[0] + t * a.direction[0], a.point[1] + t * a.direction[1]];
      const d = Math.hypot(q[0] - brut[0], q[1] - brut[1]);
      if (d <= tolMm) candidats.push({ type: "intersection", point: q, nom: `${a.nom} × ${b.nom}`, distance: d, croise: [a, b] });
    }
  }
  candidats.sort((a, b) => (RANG[a.type] ?? 99) - (RANG[b.type] ?? 99) || a.distance - b.distance);
  if (candidats.length) return { point: candidats[0].point, accroche: candidats[0], candidats, alignements: [] };
  // l'alignement sur un point connu (un trait pointillé le montre)
  let al = null;
  for (const a of accroches.points || []) {
    if (Math.abs(a.point[0] - brut[0]) <= tolMm && (!al || Math.abs(a.point[0] - brut[0]) < al.d)) al = { d: Math.abs(a.point[0] - brut[0]), ax: 0, a };
    if (Math.abs(a.point[1] - brut[1]) <= tolMm && (!al || Math.abs(a.point[1] - brut[1]) < al.d)) al = { d: Math.abs(a.point[1] - brut[1]), ax: 1, a };
  }
  const g = grille();
  if (al) {
    const p = al.ax === 0 ? [al.a.point[0], g[1]] : [g[0], al.a.point[1]];
    return { point: p, accroche: { type: "alignement", point: p, nom: "alignement" }, candidats: [], alignements: [[al.a.point, p]] };
  }
  return { point: g, accroche: { type: "grille", point: g, nom: "" }, candidats: [], alignements: [] };
}

// ------------------------------------------------------------------ les objets sous le doigt
// Le point et huit points sur un cercle de ``rayon`` px : chaque objet touché garde sa plus petite distance (0 au centre).
export function objetsSous(zone, x, y, rayon) {
  const vus = new Map();
  const essais = [[0, 0]];
  for (let i = 0; i < 8; i++) essais.push([rayon * Math.cos(i * Math.PI / 4), rayon * Math.sin(i * Math.PI / 4)]);
  for (const [dx, dy] of essais) {
    for (const el of document.elementsFromPoint(x + dx, y + dy)) {
      if (!zone.contains(el)) continue;
      const g = el.closest("g[data-sq-objet]");
      if (!g) continue;
      const cle = `${g.dataset.sqObjet}:${g.dataset.sqCopie || 0}`;
      const d = Math.hypot(dx, dy);
      if (!vus.has(cle) || vus.get(cle).distance > d) vus.set(cle, { objet: +g.dataset.sqObjet, copie: +(g.dataset.sqCopie || 0), role: g.dataset.sqRole, distance: d });
    }
  }
  return [...vus.values()].sort((a, b) => a.distance - b.distance);
}

// ------------------------------------------------------------------ les pointeurs
export function cablerGestes({ zone, racine = zone, vue, signal, rappels }) {
  const pointeurs = new Map();             // id → { x, y }
  let appui = null;                        // le geste à un pointeur en cours
  let pince = null;                        // { d0, c0 } : deux doigts
  let dernierToucher = null;               // { t, x, y } : pour le double toucher
  let avalerJusqua = 0;
  const maintenant = () => performance.now();
  function info(ev, a = appui) {
    return { x: ev.clientX, y: ev.clientY, modele: vue.versModele(ev.clientX, ev.clientY), type: ev.pointerType || "mouse",
      cible: a ? a.cible : ev.target, loupe: !!(a && a.loupe), maj: !!ev.shiftKey, depart: a ? { x: a.x, y: a.y, modele: a.modele } : null };
  }
  // ce que le dessin ne prend pas : les bulles, la mini-barre, la saisie, la ligne de commande (leurs boutons font leurs clics)
  const horsDessin = (t) => !!(t && t.closest && t.closest(".sq-ui"));

  zone.addEventListener("pointerdown", (ev) => {
    if (horsDessin(ev.target)) return;
    if (ev.pointerType === "mouse" && ev.button === 1) {           // le bouton du milieu : déplacer la vue
      ev.preventDefault();
      appui = { id: ev.pointerId, x: ev.clientX, y: ev.clientY, px: ev.clientX, py: ev.clientY, vue: true, bouge: true, cible: ev.target };
      try { zone.setPointerCapture(ev.pointerId); } catch (e) { /* relâché */ }
      return;
    }
    if (ev.pointerType === "mouse" && ev.button !== 0) return;
    pointeurs.set(ev.pointerId, { x: ev.clientX, y: ev.clientY });
    if (pointeurs.size === 2) {
      if (appui && appui.geste) appui.geste.annuler();
      clearTimeout(appui && appui.minuterie);
      appui = null;
      rappels.pince && rappels.pince();
      const [a, b] = [...pointeurs.values()];
      pince = { d0: Math.hypot(a.x - b.x, a.y - b.y), c0: [(a.x + b.x) / 2, (a.y + b.y) / 2] };
      return;
    }
    if (pointeurs.size > 2) return;
    try { zone.setPointerCapture(ev.pointerId); } catch (e) { /* relâché */ }
    appui = { id: ev.pointerId, x: ev.clientX, y: ev.clientY, px: ev.clientX, py: ev.clientY, t: maintenant(), type: ev.pointerType,
      cible: ev.target, modele: vue.versModele(ev.clientX, ev.clientY), bouge: false, geste: null, loupe: false, minuterie: 0 };
    if (ev.pointerType !== "mouse") {
      const a = appui;
      // une paroi trop mince sous le doigt : la loupe tout de suite ; sinon après l'appui immobile
      if (rappels.loupeTout && rappels.loupeTout(info(ev, a), ev)) a.loupe = true;
      else a.minuterie = setTimeout(() => { if (appui === a && !a.bouge && rappels.loupe) a.loupe = !!rappels.loupe(info({ clientX: a.px, clientY: a.py, pointerType: a.type }, a), ev); }, APPUI_LOUPE_MS);
    }
    if (ev.pointerType !== "mouse") ev.preventDefault();
  }, { signal });

  zone.addEventListener("pointermove", (ev) => {
    if (pointeurs.has(ev.pointerId)) pointeurs.set(ev.pointerId, { x: ev.clientX, y: ev.clientY });
    if (pince && pointeurs.size === 2) {
      const [a, b] = [...pointeurs.values()];
      const d = Math.hypot(a.x - b.x, a.y - b.y), c = [(a.x + b.x) / 2, (a.y + b.y) / 2];
      if (pince.d0 > 0 && d > 0) vue.zoomer(d / pince.d0, c[0], c[1]);
      vue.deplacer(c[0] - pince.c0[0], c[1] - pince.c0[1]);
      pince = { d0: d, c0: c };
      return;
    }
    const a = appui;
    if (!a || ev.pointerId !== a.id) {
      if (!a && ev.pointerType === "mouse" && !horsDessin(ev.target) && rappels.survol) rappels.survol(info(ev, null), ev);
      return;
    }
    if (a.vue) { vue.deplacer(ev.clientX - a.px, ev.clientY - a.py); a.px = ev.clientX; a.py = ev.clientY; return; }
    if (!a.bouge && Math.hypot(ev.clientX - a.x, ev.clientY - a.y) <= SEUIL_GLISSER) return;
    if (!a.bouge) {
      a.bouge = true;
      clearTimeout(a.minuterie);
      if (!a.loupe) {
        a.geste = rappels.debut ? rappels.debut(info(ev), ev) : null;
        if (!a.geste) a.vue = true;
      }
    }
    if (a.loupe) { rappels.loupe(info(ev), ev); a.px = ev.clientX; a.py = ev.clientY; return; }
    if (a.vue) { vue.deplacer(ev.clientX - a.px, ev.clientY - a.py); a.px = ev.clientX; a.py = ev.clientY; return; }
    if (a.geste) a.geste.glisser(info(ev), ev);
    a.px = ev.clientX; a.py = ev.clientY;
  }, { signal });

  function finir(ev, annule) {
    pointeurs.delete(ev.pointerId);
    if (pince) { if (pointeurs.size < 2) pince = null; appui = null; return; }
    const a = appui;
    if (!a || ev.pointerId !== a.id) return;
    appui = null;
    clearTimeout(a.minuterie);
    if (annule) { if (a.geste) a.geste.annuler(); return; }
    if (a.vue) return;
    avalerJusqua = maintenant() + CLIC_AVALE_MS;
    const i = info(ev, a);
    if (a.geste) { a.geste.fin(i, ev); return; }
    if (a.loupe) { rappels.toucher(i, ev); return; }
    // un toucher bref : double toucher sur le fond → vue entière
    const t = maintenant();
    const fond = !ev.target.closest || (!ev.target.closest("g[data-sq-objet]") && !ev.target.closest("[data-sq-cote]"));
    if (fond && dernierToucher && t - dernierToucher.t < DOUBLE_MS && Math.hypot(dernierToucher.x - ev.clientX, dernierToucher.y - ev.clientY) < 30) {
      dernierToucher = null;
      if (rappels.double) rappels.double(i, ev);
      return;
    }
    dernierToucher = fond ? { t, x: ev.clientX, y: ev.clientY } : null;
    rappels.toucher(i, ev);
  }
  zone.addEventListener("pointerup", (ev) => finir(ev, false), { signal });
  zone.addEventListener("pointercancel", (ev) => finir(ev, true), { signal });
  zone.addEventListener("lostpointercapture", (ev) => { if (appui && ev.pointerId === appui.id && !pointeurs.has(ev.pointerId)) appui = null; }, { signal });
  // le clic de compatibilité qui suit un toucher pris par le dessin n'atteint pas ce qui est venu sous le doigt (la
  // mini-barre, une bulle « Lequel ? », la pilule) — mais un vrai toucher (son propre appui, sur ce qu'il clique) passe,
  // si vite qu'il vienne. Écouté sur toute la coque (racine). Le pavé se garde lui-même depuis 55889ca (une touche ne
  // joue qu'au clic d'un appui commencé sur elle) : cet avaleur ne sert plus qu'à la mini-barre et aux bulles.
  let dernierAppui = null;
  racine.addEventListener("pointerdown", (ev) => { dernierAppui = ev.target; }, { capture: true, signal });
  racine.addEventListener("click", (ev) => {
    if (maintenant() >= avalerJusqua || !ev.target || !ev.target.closest) return;
    if (!horsDessin(ev.target) && zone.contains(ev.target)) return;
    const meme = dernierAppui && (ev.target === dernierAppui || ev.target.contains(dernierAppui) || dernierAppui.contains(ev.target));
    if (!meme) { ev.preventDefault(); ev.stopPropagation(); }
  }, { capture: true, signal });
  // la molette zoome autour du pointeur (le dessin ne défile jamais)
  zone.addEventListener("wheel", (ev) => {
    if (horsDessin(ev.target)) return;
    ev.preventDefault();
    vue.zoomer(Math.exp(-ev.deltaY * (ev.deltaMode === 1 ? 0.05 : 0.0015)), ev.clientX, ev.clientY);
  }, { passive: false, signal });
  zone.addEventListener("dblclick", (ev) => {
    if (horsDessin(ev.target) || ev.target.closest("g[data-sq-objet]") || ev.target.closest("[data-sq-cote]")) return;
    if (rappels.double) rappels.double(info(ev, null), ev);
  }, { signal });
  zone.addEventListener("contextmenu", (ev) => { if (!horsDessin(ev.target)) ev.preventDefault(); }, { signal });

  return {
    annuler() { if (appui && appui.geste) appui.geste.annuler(); if (appui) clearTimeout(appui.minuterie); appui = null; },
    enCours: () => !!(appui && appui.bouge),
  };
}
