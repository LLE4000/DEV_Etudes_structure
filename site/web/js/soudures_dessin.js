// LE DESSIN DES SOUDURES, CÔTÉ GESTES (disposition « phrase », js/soudures.js le monte) : toucher un objet l'ouvre
// (sa bulle, son mot, sa cote) ; deux cibles sous le doigt, « Lequel ? » les nomme ; un appui long montre la loupe ; sur
// le pourtour libre d'un tube, appuyer puis glisser pose un arc. Ce que js/plan.js fait déjà (souder un bord, glisser la
// charge, tourner un arc, les boutons data-agir) n'est pas refait ici : ce fichier lui laisse le geste, ou le reprend
// quand plan.js ne le voit pas (le doigt à côté d'un bord mince).
//
// Ce que le dessin porte (le moteur Python l'écrit ; § 15 de la spec, complété) :
//   [data-sd-nom="…"]          une CIBLE (son nom, que « Lequel ? » écrit). Un bord soudé n'en est pas une : son
//                              cordon l'est (sa bande) ; un bord libre l'est (le toucher le soude).
//   [data-sd-fiche="cordon:<id>|arc:<id>|point:<i>|station:<c>:<k>|g"]  ouvre la bulle : son contenu est le
//                              <template data-sd-fiche="…"> du même nom, dans #resultat (le moteur l'écrit).
//   [data-sd-mot="<mot>"][data-sd-champ="<champ>"]  ouvre ce mot de la phrase, sur ce champ (une cote, la charge, R,
//                              l'étiquette du profilé, la cote z de l'élévation).
//   [data-sd-mots="m1 m2"]     les mots dont l'objet dépend : ouvrir l'un l'allume (.sdr-allume) ; le toucher allume
//                              le premier dans la phrase.
//   [data-sd-champ]            la cote d'un champ : allumée (.sdr-actif) quand ce champ a le curseur ;
//   [data-sd-echo="<champ>"][data-sd-modele="… {} …"]  le <text> qui montre ce qu'on tape (js/soudures.js) — sous un nom
//                              à indice (« V_y −250 kN »), le <tspan> qui SUIT le nom : la frappe n'y récrit que le nombre.
//   [data-sd-bras], [data-sd-mg]  ouvrent le volet « Pourquoi », à la ligne [data-sd-ligne="transport"].
//   [data-sd-pourtour='{"cx","cy","r","rayon","chemin","pas"}']  le pourtour libre d'un tube (cx, cy, r : unités du
//                              dessin ; rayon : mm) : appui de 250 ms puis glisser pose un arc — « modifier » au chemin,
//                              valeur {debut, fin} en degrés (sens trigonométrique, 0° sur +u).
//   [data-sd-poignee="<arc>:debut|fin|centre"] (avec data-plan-tourner) : au doigt, la loupe suit le glisser ; elle
//                              porte aussi data-sd-fiche="arc:<id>" : TOUCHÉE, elle ouvre la fiche de son arc (un arc
//                              court, au téléphone, est couvert par ses poignées et son point).
//   Les objets de plan.js gardent leurs attributs : data-plan-clic (bord, pastille, angle), data-plan-glisser (la
//   charge, un tronçon), data-plan-tourner (les poignées d'arc). Une pastille porte role="switch" (jamais
//   role="button" : l'aimant de plan.js prendrait alors le toucher d'une bande voisine).
//   Un trait de toucher (stroke transparent) s'écrit en UNITÉS DU DESSIN, sans vector-effect : mesuré au banc
//   (Chromium), un trait de toucher « non-scaling-stroke » de 24 px n'en couvrait qu'environ la moitié au téléphone.

const RAYON_DOIGT = 11;        // px : ce que couvre un doigt autour du point touché
const SEUIL = { mouse: 5, pen: 8, touch: 10 };   // un appui qui bouge plus est un glisser (la valeur de js/compact.js)
const APPUI_LONG_MS = 250;
const LOUPE_DIAMETRE = 112;
const LOUPE_HAUSSE = 90;       // px : le centre de la loupe au-dessus du doigt
const LOUPE_ZOOM = 3;
const AVALER_MS = 500;         // au doigt, le clic qui suit un toucher pris ici est avalé
const PLAN_TAPE = "[data-plan-clic], [data-plan-cote], [data-plan-pk], [data-plan-champ], [data-plan-sec]";
// les petites cibles explicites : touchées en plein, elles l'emportent sans « Lequel ? »
const PETITES = "[data-sd-pastille], [data-sd-cote], [data-sd-angle], [data-sd-critique], [data-sd-g], [data-sd-charge], [data-sd-poignee], [data-sd-station], [data-sd-mot]";

const lire = (el, cle) => { try { return JSON.parse(el.dataset[cle]); } catch (e) { return null; } };
const echapper = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const fr = (v, nd) => (Math.round(v * 10 ** nd) / 10 ** nd).toFixed(nd).replace(".", ",").replace("-", "−");

export function cablerDessin({ bench, stage, resultat, envoyer, signal, toast, ouvrirMot, ouvrirVolet, fermerEditeur, flash, lier, surDessin = null }) {
  const fini = () => signal.aborted;
  const vue = () => stage.querySelector(".view.on .draw");
  const svgVue = () => stage.querySelector(".view.on .draw > svg");

  const creer = (id, cls, attrs = {}) => {
    const e = document.createElement("div");
    e.id = id;
    e.className = cls;
    e.hidden = true;
    Object.entries(attrs).forEach(([k, v]) => e.setAttribute(k, v));
    bench.appendChild(e);
    return e;
  };
  const bulle = creer("sdr-bulle", "sdr-bulle", { role: "dialog", "aria-label": "Détail" });
  const lequel = creer("sdr-lequel", "sdr-lequel", { role: "dialog", "aria-label": "Lequel ?" });
  const loupe = creer("sdr-loupe", "sdr-loupe", { "aria-hidden": "true" });
  signal.addEventListener("abort", () => { bulle.remove(); lequel.remove(); loupe.remove(); }, { once: true });

  // ------------------------------------------------------------------ les cibles autour du doigt
  // On sonde la page en 17 points d'un disque (le centre, puis deux couronnes) : la vraie géométrie, traits épais de
  // toucher compris, et pas la boîte englobante (celle d'un cercle couvre tout le tube). À chaque point, le premier de
  // la pile (ce qu'on voit) ; dessous, les seules GRANDES cibles (deux faces d'âme à 7 px l'une de l'autre : le trait
  // de toucher de la seconde couvre la première partout — sans cela, on ne l'atteindrait jamais)
  function cibles(x, y, rayon) {
    const d = vue();
    if (!d) return [];
    const vus = new Map();
    const points = [[0, 0]];
    if (rayon > 0) for (const r of [rayon * 0.55, rayon]) for (let k = 0; k < 8; k++) points.push([r * Math.cos(k * Math.PI / 4), r * Math.sin(k * Math.PI / 4)]);
    for (const [dx, dy] of points) {
      const dist = Math.hypot(dx, dy);
      let premier = null;
      for (const el of document.elementsFromPoint(x + dx, y + dy)) {
        if (!d.contains(el)) continue;
        const c = el.closest("[data-sd-nom]");
        if (!c || !d.contains(c) || c === premier) continue;
        if (premier && c.matches(PETITES)) continue;
        const nom = c.dataset.sdNom;
        const dessus = !premier && dist === 0;
        if (!vus.has(nom) || vus.get(nom).d > dist) vus.set(nom, { el: c, d: dist, nom, dessus: dessus || (vus.has(nom) && vus.get(nom).dessus) });
        else if (dessus) vus.get(nom).dessus = true;
        if (!premier) premier = c;
      }
    }
    return [...vus.values()].sort((a, b) => a.d - b.d || (b.dessus ? 1 : 0) - (a.dessus ? 1 : 0));
  }
  // une seule cible, ou une PETITE cible vue sous le centre du doigt (une pastille, une cote, G…) : pas de question
  const ambigu = (cands) => {
    if (cands.length < 2) return false;
    const dessus = cands.find((c) => c.dessus);
    return !(dessus && dessus.el.matches(PETITES));
  };

  // ------------------------------------------------------------------ ce que fait un toucher sur une cible
  // ``pris`` : plan.js a déjà joué ce toucher (une pastille, un bord sous le doigt) — on ne fait que lier le mot
  function agir(el, pris = false) {
    if (!el || fini()) return;
    const mots = (el.dataset.sdMots || "").split(/\s+/).filter(Boolean);
    if (el.dataset.sdFiche) {
      ouvrirBulle(el.dataset.sdFiche, el);
      lier(mots[0] || "");
    } else if (el.hasAttribute("data-sd-bras") || el.hasAttribute("data-sd-mg")) {
      fermerBulle();
      ouvrirVolet("pourquoi", "transport");
    } else if (el.dataset.sdMot) {
      fermerBulle();
      ouvrirMot(el.dataset.sdMot, el.dataset.sdChamp || null);
    } else if (!pris && el.hasAttribute("data-plan-clic")) {
      // le doigt à côté d'un bord mince (« Lequel ? », ou le toucher proche) : plan.js ne l'a pas vu, on joue SON geste
      const c = lire(el, "planClic");
      if (c && c.chemin) envoyer({ chemin: c.chemin, valeur: c.valeur });
    }
    if (mots.length && !el.dataset.sdFiche) flash(mots[0]);
  }

  // ------------------------------------------------------------------ le geste
  let g = null;
  let avaler = null;        // { t, x, y } : le clic qui suivra CE toucher (au même endroit) sera avalé
  function annuler() {
    if (!g) return;
    clearTimeout(g.minuterie);
    if (g.apercu) g.apercu.remove();
    g = null;
    cacherLoupe();
  }
  document.addEventListener("pointerdown", (ev) => {
    if (fini()) return;
    if (!ev.isPrimary) { annuler(); return; }      // un deuxième doigt : on pince, le geste n'est plus à nous
    if (ev.pointerType === "mouse" && ev.button !== 0) return;
    const d = vue();
    if (!d || !ev.target.closest || !d.contains(ev.target)) { if (!ev.target.closest || !ev.target.closest("#sdr-lequel")) fermerLequel(); return; }
    fermerLequel();
    const doigt = ev.pointerType !== "mouse";
    const direct = ev.target.closest("[data-sd-nom]");
    const cands = doigt ? cibles(ev.clientX, ev.clientY, RAYON_DOIGT) : (direct ? [{ el: direct, d: 0, nom: direct.dataset.sdNom }] : []);
    const base = { id: ev.pointerId, x: ev.clientX, y: ev.clientY, doigt, seuil: SEUIL[ev.pointerType] || 5 };
    if (doigt && ambigu(cands)) {
      // deux cibles sous le doigt : ni plan.js ni la toile ne prennent ce toucher, « Lequel ? » le tranche au lâcher
      ev.stopPropagation();
      g = { ...base, mode: "lequel", cands, minuterie: 0 };
      // (tenu, ce toucher devient la loupe : c'est elle qui départage au plus près)
      g.minuterie = setTimeout(appuiLong, APPUI_LONG_MS);
      return;
    }
    g = { ...base, mode: "appui", cible: cands.length ? cands[0].el : null, pris: !!ev.target.closest(PLAN_TAPE),
      pourtour: ev.target.closest("[data-sd-pourtour]"), poignee: ev.target.closest("[data-sd-poignee]"), minuterie: 0 };
    if (doigt) g.minuterie = setTimeout(appuiLong, APPUI_LONG_MS);
  }, { capture: true, signal });

  addEventListener("pointermove", (ev) => {
    if (!g || ev.pointerId !== g.id) return;
    const loin = Math.hypot(ev.clientX - g.x, ev.clientY - g.y) > g.seuil;
    if (g.mode === "appui" || g.mode === "lequel") {
      if (!loin) return;
      clearTimeout(g.minuterie);
      // un glisser : la toile ou plan.js le jouent ; au doigt, la loupe suit une poignée d'arc
      if (g.mode === "appui" && g.doigt && g.poignee) { g.mode = "poignee"; montrerLoupe(ev.clientX, ev.clientY); return; }
      g = null;
      return;
    }
    if (g.mode === "poignee" || g.mode === "loupe") { montrerLoupe(ev.clientX, ev.clientY); return; }
    if (g.mode === "arc") suivreArc(ev);
  }, { passive: true, signal });

  addEventListener("pointerup", (ev) => {
    if (!g || ev.pointerId !== g.id || fini()) return;
    const geste = g;
    g = null;
    clearTimeout(geste.minuterie);
    // (un glisser — une poignée, un arc posé — ne donne pas de clic : rien à avaler, et le toucher suivant passe)
    if (geste.doigt && ["appui", "lequel", "loupe"].includes(geste.mode)) avaler = { t: performance.now(), x: ev.clientX, y: ev.clientY };
    if (geste.mode === "appui") {
      if (!geste.cible) { fermerBulle(); fermerEditeur(); return; }      // le vide : la bulle et l'éditeur se ferment
      agir(geste.cible, geste.pris);
      return;
    }
    if (geste.mode === "lequel") { montrerLequel(geste.cands, ev.clientX, ev.clientY); return; }
    if (geste.mode === "poignee") { cacherLoupe(); return; }
    if (geste.mode === "loupe") {
      cacherLoupe();
      const cands = cibles(ev.clientX, ev.clientY, 3);
      if (ambigu(cands)) montrerLequel(cands, ev.clientX, ev.clientY);
      else if (cands.length) agir(cands[0].el, false);
      return;
    }
    if (geste.mode === "arc") finirArc(geste);
  }, { signal });
  addEventListener("pointercancel", (ev) => {
    // (le pointercancel rejoué ici même pour plan.js et la toile n'annule pas NOTRE geste)
    if (!ev.isTrusted || !g || ev.pointerId !== g.id) return;
    annuler();
  }, { signal });
  // au doigt, le clic qui suit un toucher pris ici tomberait sur ce qui vient d'apparaître sous le doigt (une touche du
  // pavé, un choix de « Lequel ? ») : il est avalé
  document.addEventListener("click", (ev) => {
    const a = avaler;
    avaler = null;
    if (!a || performance.now() - a.t > AVALER_MS || Math.hypot(ev.clientX - a.x, ev.clientY - a.y) > 16) return;
    if (ev.target.closest && ev.target.closest("#stage")) return;
    ev.stopPropagation();
    ev.preventDefault();
  }, { capture: true, signal });

  // l'appui long : la loupe (la toile et plan.js lâchent ce geste — un pointercancel leur est rejoué), ou, sur le
  // pourtour libre d'un tube, le début d'un arc
  function appuiLong() {
    if (!g || (g.mode !== "appui" && g.mode !== "lequel") || fini()) return;
    if (g.poignee || (g.cible && g.cible.hasAttribute("data-plan-glisser"))) {
      g.mode = "poignee";
      montrerLoupe(g.x, g.y);
      return;
    }
    stage.dispatchEvent(new PointerEvent("pointercancel", { pointerId: g.id, bubbles: true, pointerType: "touch", isPrimary: true }));
    if (g.pourtour) { debutArc(); return; }
    g.mode = "loupe";
    montrerLoupe(g.x, g.y);
  }

  // ------------------------------------------------------------------ la loupe : ×3, au-dessus du doigt, avec ce qu'on vise
  let loupeSvg = null;
  function montrerLoupe(x, y, texte = null) {
    const svg = svgVue();
    const m = svg && svg.getScreenCTM();
    if (!m) return;
    if (loupe.hidden || !loupeSvg) {
      loupe.innerHTML = "";
      loupeSvg = svg.cloneNode(true);
      loupeSvg.removeAttribute("id");
      loupeSvg.querySelectorAll("[id]").forEach((e) => e.removeAttribute("id"));
      loupeSvg.removeAttribute("style");
      loupeSvg.setAttribute("class", "sdr-loupe-svg");
      loupeSvg.setAttribute("preserveAspectRatio", "xMidYMid meet");
      loupe.appendChild(loupeSvg);
      const v = document.createElement("span");
      v.className = "sdr-loupe-v";
      loupe.appendChild(v);
      loupe.hidden = false;
    }
    // le point visé, en unités du dessin ; la fenêtre de la loupe : trois fois plus près
    const p = svg.createSVGPoint();
    p.x = x; p.y = y;
    const q = p.matrixTransform(m.inverse());
    const w = LOUPE_DIAMETRE / (LOUPE_ZOOM * Math.abs(m.a || 1));
    loupeSvg.setAttribute("viewBox", `${q.x - w / 2} ${q.y - w / 2} ${w} ${w}`);
    // les objets que plan.js déplace pendant son glisser : la loupe prend leur pose
    svg.querySelectorAll(".sf-glisse").forEach((src) => {
      const k = src.dataset.sdPoignee || src.dataset.sdNom;
      if (!k) return;
      const dst = loupeSvg.querySelector(`[data-sd-poignee="${CSS.escape(k)}"], [data-sd-nom="${CSS.escape(k)}"]`);
      if (dst) dst.setAttribute("transform", src.getAttribute("transform") || "");
    });
    let lx = x, ly = y - LOUPE_HAUSSE;
    if (ly - LOUPE_DIAMETRE / 2 < 4) { ly = y; lx = x + (x < innerWidth / 2 ? 1 : -1) * (LOUPE_HAUSSE + 10); }
    lx = Math.min(Math.max(lx, LOUPE_DIAMETRE / 2 + 4), innerWidth - LOUPE_DIAMETRE / 2 - 4);
    loupe.style.left = `${Math.round(lx - LOUPE_DIAMETRE / 2)}px`;
    loupe.style.top = `${Math.round(ly - LOUPE_DIAMETRE / 2)}px`;
    const v = loupe.querySelector(".sdr-loupe-v");
    if (texte !== null) v.textContent = texte;
    else {
      const c = cibles(x, y, 3);
      v.textContent = c.length ? c[0].nom : "";
    }
    v.hidden = !v.textContent;
  }
  function cacherLoupe() { loupe.hidden = true; loupe.innerHTML = ""; loupeSvg = null; }

  // ------------------------------------------------------------------ un arc posé au doigt sur le pourtour libre
  const angleDe = (d, ev) => {
    const svg = svgVue(), m = svg && svg.getScreenCTM();
    if (!m) return 0;
    const p = svg.createSVGPoint();
    p.x = ev.clientX; p.y = ev.clientY;
    const q = p.matrixTransform(m.inverse());
    return Math.atan2(-(q.y - d.cy), q.x - d.cx) * 180 / Math.PI;
  };
  function debutArc() {
    const d = lire(g.pourtour, "sdPourtour");
    if (!d) { g.mode = "loupe"; montrerLoupe(g.x, g.y); return; }
    const pas = d.pas || 15;
    const a0 = Math.round(angleDe(d, { clientX: g.x, clientY: g.y }) / pas) * pas;
    const apercu = document.createElementNS("http://www.w3.org/2000/svg", "path");
    apercu.setAttribute("class", "sdr-apercu-arc");
    g.pourtour.parentNode.appendChild(apercu);
    Object.assign(g, { mode: "arc", d, pas, a0, brut: a0, balayage: 0, apercu });
    montrerLoupe(g.x, g.y, `${fr(((a0 % 360) + 360) % 360, 0)}°`);
  }
  function suivreArc(ev) {
    const a = angleDe(g.d, ev);
    // l'angle déroulé (un arc peut passer 180° et 0°)
    let da = a - g.brut;
    while (da > 180) da -= 360;
    while (da < -180) da += 360;
    g.brut += da;
    g.balayage = Math.round((g.brut - g.a0) / g.pas) * g.pas;
    const b = Math.max(-355, Math.min(355, g.balayage));
    const { cx, cy, r } = g.d, rad = Math.PI / 180;
    const x0 = cx + r * Math.cos(g.a0 * rad), y0 = cy - r * Math.sin(g.a0 * rad);
    const x1 = cx + r * Math.cos((g.a0 + b) * rad), y1 = cy - r * Math.sin((g.a0 + b) * rad);
    g.apercu.setAttribute("d", b ? `M ${x0} ${y0} A ${r} ${r} 0 ${Math.abs(b) > 180 ? 1 : 0} ${b > 0 ? 0 : 1} ${x1} ${y1}` : "");
    // le libellé du geste : la longueur déposée et le balayage (rayon × angle : l'aperçu, pas un résultat)
    const L = Math.abs(b) * rad * (g.d.rayon || r);
    montrerLoupe(ev.clientX, ev.clientY, b ? `${fr(L, 0)} mm · ${fr(Math.abs(b), 0)}°` : `${fr(((g.a0 % 360) + 360) % 360, 0)}°`);
  }
  function finirArc(geste) {
    cacherLoupe();
    if (geste.apercu) geste.apercu.remove();
    if (!geste.balayage) return;
    const b = Math.max(-355, Math.min(355, geste.balayage));
    const debut = b > 0 ? geste.a0 : geste.a0 + b;
    envoyer({ chemin: geste.d.chemin, valeur: { debut, fin: debut + Math.abs(b) } });
  }

  // ------------------------------------------------------------------ « Lequel ? »
  let choix = [];
  function montrerLequel(cands, x, y) {
    choix = cands.slice(0, 4);
    lequel.innerHTML = '<b class="sdr-lequel-t">Lequel ?</b><div class="sdr-lequel-l">'
      + choix.map((c, i) => `<button type="button" data-sd-cible="${i}">${echapper(c.nom)}</button>`).join("") + "</div>";
    lequel.hidden = false;
    const w = lequel.offsetWidth, h = lequel.offsetHeight;
    const left = Math.min(Math.max(8, x - w / 2), innerWidth - w - 8);
    const top = y - h - 24 > 8 ? y - h - 24 : Math.min(y + 24, innerHeight - h - 8);
    lequel.style.left = `${Math.round(left)}px`;
    lequel.style.top = `${Math.round(top)}px`;
  }
  function fermerLequel() { if (!lequel.hidden) { lequel.hidden = true; lequel.innerHTML = ""; choix = []; } }
  lequel.addEventListener("click", (ev) => {
    const b = ev.target.closest("[data-sd-cible]");
    if (!b) return;
    ev.stopPropagation();
    const c = choix[+b.dataset.sdCible];
    fermerLequel();
    if (!c) return;
    // le dessin a pu être refait entre-temps : la cible du même nom
    const el = c.el.isConnected ? c.el : (vue() && vue().querySelector(`[data-sd-nom="${CSS.escape(c.nom)}"]`));
    agir(el, false);
  }, { signal });

  // ------------------------------------------------------------------ la bulle : près de l'objet (PC), au-dessus de la carte (doigt)
  let ancreBulle = null;
  function ouvrirBulle(cle, ancre) {
    const tpl = resultat.querySelector(`template[data-sd-fiche="${CSS.escape(cle)}"]`);
    if (!tpl) return false;
    fermerEditeur();
    bulle.innerHTML = '<button type="button" class="sdr-x" data-sd-bulle="fermer" aria-label="Fermer" title="Fermer (Échap)">✕</button>' + tpl.innerHTML;
    bulle.dataset.objet = cle;
    bulle.hidden = false;
    ancreBulle = ancre;
    placerBulle();
    return true;
  }
  function placerBulle() {
    if (bulle.hidden) return;
    const s = stage.getBoundingClientRect();
    const a = ancreBulle && ancreBulle.isConnected ? ancreBulle.getBoundingClientRect() : null;
    bulle.style.left = bulle.style.top = bulle.style.bottom = "";
    if (bench.dataset.sdMode === "feuille") {
      // au doigt : posée en bas de la toile, au-dessus de la carte ; en haut si l'objet est dans la moitié basse
      const haut = !!a && a.top + a.height / 2 > s.top + s.height / 2;
      bulle.dataset.cote = haut ? "haut" : "bas";
      if (haut) bulle.style.top = `${Math.round(Math.max(s.top, 0) + 8)}px`;
      else bulle.style.bottom = `${Math.round(Math.max(8, innerHeight - Math.min(s.bottom, innerHeight) + 8))}px`;
      return;
    }
    bulle.dataset.cote = "pres";
    const w = bulle.offsetWidth, h = bulle.offsetHeight;
    let x = a ? a.right + 14 : s.left + 16, y = a ? a.top + a.height / 2 - h / 2 : s.top + 16;
    if (a && x + w > Math.min(innerWidth, s.right) - 8) x = a.left - w - 14;
    x = Math.min(Math.max(x, s.left + 8), innerWidth - w - 8);
    y = Math.min(Math.max(y, s.top + 8), innerHeight - h - 8);
    bulle.style.left = `${Math.round(x)}px`;
    bulle.style.top = `${Math.round(y)}px`;
  }
  function fermerBulle() {
    if (bulle.hidden) return;
    bulle.hidden = true;
    bulle.innerHTML = "";
    delete bulle.dataset.objet;
    ancreBulle = null;
    lier("");
  }
  bulle.addEventListener("click", (ev) => {
    if (ev.target.closest('[data-sd-bulle="fermer"]')) { ev.stopPropagation(); fermerBulle(); return; }
    const o = ev.target.closest("[data-sd-ouvrir]");
    if (o) { ev.stopPropagation(); fermerBulle(); ouvrirMot(o.dataset.sdOuvrir, o.dataset.sdChamp || null); return; }
    // une action (data-agir : plan.js l'envoie) : la bulle se ferme, la réponse refait le dessin
    if (ev.target.closest("[data-agir]")) setTimeout(() => { if (!fini()) fermerBulle(); });
  }, { signal });

  // ------------------------------------------------------------------ allumer les objets du mot ouvert, et la cote du champ
  let allumeMot = "", allumeChamp = "";
  function allumer(mot = allumeMot, champ = allumeChamp) {
    allumeMot = mot || "";
    allumeChamp = champ || "";
    stage.querySelectorAll(".sdr-allume").forEach((e) => e.classList.remove("sdr-allume"));
    stage.querySelectorAll(".sdr-actif").forEach((e) => e.classList.remove("sdr-actif"));
    if (allumeMot) stage.querySelectorAll(`[data-sd-mots~="${CSS.escape(allumeMot)}"]`).forEach((e) => e.classList.add("sdr-allume"));
    if (allumeMot && allumeChamp) stage.querySelectorAll(`[data-sd-champ="${CSS.escape(allumeChamp)}"]`).forEach((e) => e.classList.add("sdr-actif"));
  }

  // ------------------------------------------------------------------ le RECADRAGE : la feuille d'un mot ouverte (au doigt), le
  // dessin se resserre sur les objets de ce mot et sur les cordons — la cote qu'on tape reste grande, au-dessus de la
  // feuille. Une transformation d'affichage seulement (le viewBox du dessin) ; rendu tel quel à la fermeture.
  let motRecadre = "";
  function recadrer(mot) { motRecadre = mot || ""; appliquerRecadrage(); }
  function appliquerRecadrage() {
    stage.querySelectorAll("svg[data-sd-vue]").forEach((s) => {
      if (s.dataset.sdVueOrigine === undefined) s.dataset.sdVueOrigine = s.getAttribute("viewBox") || "";
      else if (s.dataset.sdVueOrigine) s.setAttribute("viewBox", s.dataset.sdVueOrigine);
    });
    const svg = svgVue();
    if (!motRecadre || !svg || !svg.dataset.sdVueOrigine || (svg.style.transform && svg.style.transform !== "none")) return;
    const objets = [...svg.querySelectorAll(`[data-sd-mots~="${CSS.escape(motRecadre)}"]`)];
    if (!objets.length) return;
    objets.push(...svg.querySelectorAll("[data-sd-cordon]"));
    const m = svg.getScreenCTM();
    if (!m) return;
    const inv = m.inverse(), p = svg.createSVGPoint();
    let x1 = Infinity, y1 = Infinity, x2 = -Infinity, y2 = -Infinity;
    objets.forEach((o) => {
      const r = o.getBoundingClientRect();
      if (!r.width && !r.height) return;
      [[r.left, r.top], [r.right, r.bottom]].forEach(([x, y]) => {
        p.x = x; p.y = y;
        const q = p.matrixTransform(inv);
        x1 = Math.min(x1, q.x); y1 = Math.min(y1, q.y); x2 = Math.max(x2, q.x); y2 = Math.max(y2, q.y);
      });
    });
    if (!Number.isFinite(x1)) return;
    const [, , w0, h0] = svg.dataset.sdVueOrigine.split(/[\s,]+/).map(Number);
    let w = (x2 - x1) * 1.24, h = (y2 - y1) * 1.24;
    // jamais plus de trois fois plus près, jamais plus loin que le dessin entier
    w = Math.min(Math.max(w, w0 / 3), w0); h = Math.min(Math.max(h, h0 / 3), h0);
    const cx = (x1 + x2) / 2, cy = (y1 + y2) / 2;
    svg.setAttribute("viewBox", `${cx - w / 2} ${cy - h / 2} ${w} ${h}`);
  }

  // ------------------------------------------------------------------ le clavier sur le dessin (Entrée, Espace ; Échap)
  stage.addEventListener("keydown", (ev) => {
    if (ev.key !== "Enter" && ev.key !== " ") return;
    const el = ev.target;
    if (!el.matches || el.matches(PLAN_TAPE) || !el.matches("[data-sd-fiche], [data-sd-mot], [data-sd-bras], [data-sd-mg]")) return;
    ev.preventDefault();
    agir(el, false);
  }, { signal });
  document.addEventListener("keydown", (ev) => {
    if (ev.key !== "Escape") return;
    if (!lequel.hidden) { fermerLequel(); return; }
    if (!bulle.hidden) { const a = ancreBulle; fermerBulle(); if (a && a.isConnected && a.getAttribute("tabindex") !== null) a.focus({ preventScroll: true }); }
    annuler();
  }, { signal });

  // ------------------------------------------------------------------ après chaque réponse : le dessin et la carte sont neufs
  const veilleDessin = new MutationObserver(() => {
    if (fini()) return;
    allumer();
    appliquerRecadrage();
    fermerLequel();
    if (!bulle.hidden) {
      // l'objet de la bulle, retrouvé sur le dessin refait
      const cle = bulle.dataset.objet;
      const el = vue() && vue().querySelector(`[data-sd-fiche="${CSS.escape(cle)}"]`);
      ancreBulle = el || null;
      placerBulle();
    }
    if (surDessin) surDessin();
  });
  veilleDessin.observe(stage, { childList: true });
  const veilleCarte = new MutationObserver(() => {
    if (fini() || bulle.hidden) return;
    const cle = bulle.dataset.objet;
    const tpl = resultat.querySelector(`template[data-sd-fiche="${CSS.escape(cle)}"]`);
    if (!tpl) { fermerBulle(); return; }
    bulle.innerHTML = '<button type="button" class="sdr-x" data-sd-bulle="fermer" aria-label="Fermer" title="Fermer (Échap)">✕</button>' + tpl.innerHTML;
    placerBulle();
  });
  veilleCarte.observe(resultat, { childList: true });
  signal.addEventListener("abort", () => { veilleDessin.disconnect(); veilleCarte.disconnect(); annuler(); }, { once: true });
  addEventListener("resize", () => { if (!fini()) { placerBulle(); fermerLequel(); } }, { signal });

  return { fermerBulle, ouvrirBulle, allumer, recadrer };
}
