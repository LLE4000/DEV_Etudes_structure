// La BIBLIOTHÈQUE câblée dans son hôte (docs/site/BIBLIOTHEQUES.md § 2.2 et § 2.4) : la page bibliotheque-<famille>
// (js/bibliotheque.js, hôte « page ») et le panneau « Bibliothèque » d'une note (js/etabli.js, hôte « note »). Tout le
// HTML vient du moteur (api_web/biblio_<famille>.consulter, par le routeur) : ce fichier pose les fragments, relit les
// paramètres, allume la rubrique du menu et tient le volet « Pourquoi ? ». Il ne calcule rien et n'écrit aucune note.
import { toast, telecharger } from "./commun.js";

// racine : l'élément qui contient le gabarit (document pour la page, le panneau pour une note) ; demander(rubrique,
// params) rend la réponse du moteur ; apres(r) : ce que l'hôte fait de la réponse (l'adresse et le titre de la page,
// les boutons de la note) ; rubrique : celle à ouvrir d'abord (sinon celle que le menu allume) ; signal : l'AbortSignal
// du montage de l'écran (js/app.js) — à la fermeture, ses écouteurs tombent, et une réponse arrivée après n'est plus
// posée (le corps est déjà celui de l'écran suivant) ; une requête refusée parce que l'écran est fermé (EcranFerme,
// js/moteur.js) se tait
export function cablerBibliotheque({ racine, demander, apres = () => {}, rubrique = null, signal = null }) {
  const $ = (s) => racine.querySelector(s);
  const corps = $("#bib-corps"), pourquoi = $("#bib-pourquoi");
  const page = racine === document;           // la page bloque le défilement derrière le volet ; le panneau est déjà modal
  let courante = rubrique || $(".bib-m.on")?.dataset.rubrique || $(".bib-m")?.dataset.rubrique;
  const params = {};        // les paramètres de chaque rubrique visitée (gardés quand on en change)
  let derniere = null;      // la dernière réponse du moteur (sa fiche, ses cibles)
  let affichee = null;      // la rubrique dont le tableau est à l'écran
  let vueAffichee = null;   // … et sa vue (Formulaire, Calculer) et sa fiche : quand elles changent, on repart du haut
  const repliOuverts = new Set();   // les blocs repliables d'une fiche (data-repli) que l'on a ouverts : ils le restent
  // (Section quelconque) l'éditeur monté (js/sections_editeur.js, importé seulement quand une réponse porte « editeur ») :
  // il garde son état d'un calcul à l'autre — le cadre n'est plus refait pour lui
  let editeur = null;
  let enCours = 0;

  function occupe(plus) {
    enCours += plus;
    corps.setAttribute("aria-busy", enCours > 0 ? "true" : "false");
  }

  async function consulter() {
    // (sans rubrique courante — le panneau d'une note qui vient d'oublier —, le moteur choisit celle qu'il ouvre d'abord)
    const p = courante ? (params[courante] || (params[courante] = {})) : {};
    occupe(1);
    try {
      let r;
      try { r = await demander(courante, p); } catch (e) { if (e && e.name === "EcranFerme") return null; throw e; }
      if (signal && signal.aborted) return null;
      if (!r || !r.ok) {
        toast(`Le moteur a refusé : ${r ? r.erreur : "pas de réponse"}`, true);
        if (r && r.trace) console.error(r.trace);
        return null;
      }
      appliquer(r);
      apres(r);
      return r;
    } finally { occupe(-1); }
  }

  function appliquer(r) {
    if (r.editeur && editeur && editeur.vivant()) { courante = affichee = r.rubrique; params[courante] = r.params; derniere = r; editeur.appliquer(r); return; }
    if (editeur) { editeur.fermer(); editeur = null; }
    // dans la même rubrique, le tableau garde son défilement (un grand tableau — les profilés — ne remonte pas en haut
    // à chaque clic) ; la case allumée est ensuite ramenée à l'écran si elle en est sortie
    const cadre = $("#bib-tableau");
    // (Bibliothèque Autres : passer du Formulaire au calculateur, ou d'une fiche à une autre, montre le haut du nouveau
    //  contenu — la position d'une longue fiche n'a pas de sens dans le calculateur)
    const vue = `${r.rubrique}|${(r.params && r.params.vue) || ""}|${(r.params && r.params.fiche) || ""}`;
    const changeVue = r.rubrique === affichee && vue !== vueAffichee;
    const defile = r.rubrique === affichee && !changeVue ? [cadre.scrollTop, cadre.scrollLeft] : null;
    vueAffichee = vue;
    courante = affichee = r.rubrique;
    params[courante] = r.params;                           // les paramètres relus par le moteur (défauts compris)
    derniere = r;
    racine.querySelectorAll(".bib-m").forEach((b) => {
      const on = b.dataset.rubrique === courante;
      b.classList.toggle("on", on);
      b.setAttribute("aria-pressed", on ? "true" : "false");
    });
    // au téléphone, le menu des rubriques défile en largeur : la rubrique ouverte y est ramenée ENTIÈRE (la quatrième
    // rubrique de l'Acier, « Barres », restait à moitié hors de l'écran — vu sur une capture du 01/12/2026)
    const menu = racine.querySelector(".bib-menu"), mOn = menu && menu.querySelector(".bib-m.on");
    if (mOn && menu.scrollWidth > menu.clientWidth + 1) {
      const rm = menu.getBoundingClientRect(), ro = mOn.getBoundingClientRect();
      if (ro.left < rm.left) menu.scrollLeft -= rm.left - ro.left + 8;
      else if (ro.right > rm.right) menu.scrollLeft += ro.right - rm.right + 8;
    }
    const titre = $("#bib-titre");
    if (titre) titre.textContent = r.titre;
    // un menu déroulant de la barre (« Colonnes » de l'acier : <details data-garde>) ouvert le reste quand la barre est
    // réécrite — on y coche plusieurs choses de suite
    const ouverts = [...racine.querySelectorAll("#bib-barre details[data-garde][open]")].map((d) => d.dataset.garde);
    // le champ en cours de saisie garde le FOCUS quand la barre et le cadre sont réécrits (on passe d'un champ au suivant
    // avec Tab : la réponse du champ quitté ne doit pas faire perdre la main sur le champ atteint), et ce qu'on y a déjà
    // tapé y reste
    const actif = document.activeElement;
    const garde = actif && actif.dataset && actif.dataset.param && actif.closest("#bib-barre, #bib-tableau") && racine.contains(actif)
      ? { param: actif.dataset.param, zone: actif.closest("#bib-barre") ? "#bib-barre" : "#bib-tableau",
        valeur: actif.value !== actif.defaultValue ? actif.value : null, debut: actif.selectionStart, fin: actif.selectionEnd } : null;
    // une case choisie au CLAVIER garde le focus (sur la case qui porte les mêmes paramètres, sinon la sélection)
    const caseFocus = actif && actif.matches && actif.matches(`#bib-tableau ${NAVIGABLES}`) && racine.contains(actif) ? actif.dataset.sel : null;
    // (Bibliothèque Autres) un CHOIX du Formulaire, un bouton d'une fiche ou un onglet « Formulaire | Calculer » activé au
    // clavier garde le focus : sur le bouton qui porte les mêmes paramètres, sinon sur le choix allumé de sa rangée, sinon
    // sur l'onglet de la vue affichée — un bouton qui change de vue n'existe plus dans la nouvelle (sans cela, le focus
    // tombait sur la page et Tab repartait du haut : mesuré le 01/12/2026)
    const choixFocus = actif && actif.matches && racine.contains(actif)
      && actif.matches("#bib-tableau .fo-o[data-sel], #bib-tableau .fo-act button[data-sel], #bib-tableau .fo-cas, .rdm-vues button[data-valeur], "
        + "body[data-bibliotheque=\"autres\"] #bib-bande button[data-sel]")
      ? { sel: actif.dataset.sel || null, valeur: actif.dataset.valeur || null, rangee: actif.closest("[role=group]")?.getAttribute("aria-label") || null } : null;
    $("#bib-barre").innerHTML = r.barre;
    for (const g of ouverts) { const d = racine.querySelector(`#bib-barre details[data-garde="${CSS.escape(g)}"]`); if (d) d.open = true; }
    // au téléphone, un champ qui porte un texte d'exemple court (data-court) le prend : le long y serait coupé (la
    // recherche des barres : « … BE 50 », relecture du 02/12/2026)
    if (window.matchMedia && matchMedia("(max-width: 700px)").matches)
      for (const champ of racine.querySelectorAll("#bib-barre input[data-court]")) champ.placeholder = champ.dataset.court;
    // (Résistance des barres, 02/12/2026) une ZONE qui défile seule dans le cadre (data-defile, data-cle) garde son
    // défilement tant que sa clé ne change pas — le tableau d'une famille, la fiche d'une barre (une saisie dans « Vérifier
    // mes efforts » ne la fait pas remonter) ; une clé nouvelle (une autre barre) la montre EN HAUT : l'élément est neuf
    const zones = {};
    for (const z of cadre.querySelectorAll("[data-defile]")) zones[z.dataset.defile] = { cle: z.dataset.cle || "", pos: [z.scrollTop, z.scrollLeft] };
    cadre.innerHTML = r.tableau;
    if (defile) [cadre.scrollTop, cadre.scrollLeft] = defile;
    else if (changeVue) {
      [cadre.scrollTop, cadre.scrollLeft] = [0, 0];
      // au téléphone, c'est la page qui défile : la barre (les onglets) revient à l'écran si elle en était sortie
      const barre = $("#bib-barre");
      if (page && barre && barre.getBoundingClientRect().top < 0) barre.scrollIntoView({ block: "start" });
    }
    surligner(cadre);
    rendreNavigable(cadre);
    for (const bloc of cadre.querySelectorAll("[data-repli]")) if (repliOuverts.has(bloc.dataset.repli)) ouvrirRepli(bloc, true);
    // (les zones APRÈS la réouverture des volets : un volet ouvert fait la hauteur de la fiche — restaurée avant, sur une
    //  fiche encore courte, la position retombait à 0 ; le harnais l'a trouvé le 02/12/2026 : 150 px avant la saisie, 0 après)
    for (const z of cadre.querySelectorAll("[data-defile]")) {
      const avant = zones[z.dataset.defile];
      if (avant && avant.cle === (z.dataset.cle || "")) [z.scrollTop, z.scrollLeft] = avant.pos;
    }
    // une rangée de choix qui défile en largeur (le Formulaire de la Bibliothèque Autres, au téléphone) montre son choix
    // allumé, ramené au milieu de la rangée
    for (const rang of cadre.querySelectorAll(".fo-opts")) {
      const on = rang.querySelector(".on");
      if (on && rang.scrollWidth > rang.clientWidth + 1) rang.scrollLeft = Math.max(0, on.offsetLeft - (rang.clientWidth - on.offsetWidth) / 2);
    }
    if (caseFocus !== null) {
      const items = [...cadre.querySelectorAll(NAVIGABLES)];
      const cible = items.find((el) => el.dataset.sel === caseFocus) || items.find((el) => el.getAttribute("tabindex") === "0");
      if (cible) cible.focus({ preventScroll: true });
    }
    $("#bib-bande").innerHTML = r.bande;
    $("#bib-sources").innerHTML = r.sources;
    $("#bib-pq-corps").innerHTML = r.pourquoi;
    if (choixFocus) {
      // d'abord dans la MÊME rangée (deux rangées peuvent porter les mêmes paramètres : « Deux appuis » et « Ponctuelle »
      // ouvrent la même fiche)
      const rangee = choixFocus.rangee && cadre.querySelector(`[role=group][aria-label="${CSS.escape(choixFocus.rangee)}"]`);
      const memes = (zone) => (zone ? [...zone.querySelectorAll("button[data-sel]")].find((el) => el.dataset.sel === choixFocus.sel) : null);
      const cible = (rangee && (memes(rangee) || rangee.querySelector(".on")))
        || (choixFocus.sel && (memes(cadre) || memes($("#bib-bande"))))
        || (choixFocus.valeur && racine.querySelector(`.rdm-vues button[data-valeur="${CSS.escape(choixFocus.valeur)}"]`))
        || racine.querySelector(".rdm-vues button.on");
      if (cible) cible.focus({ preventScroll: true });
    }
    if (garde) {
      const el = racine.querySelector(`${garde.zone} [data-param="${CSS.escape(garde.param)}"]`);
      if (el && typeof el.focus === "function" && el.tagName !== "DIV") {
        el.focus({ preventScroll: true });
        if (garde.valeur !== null && el.tagName === "INPUT" && el.type !== "range" && el.type !== "checkbox") {
          el.value = garde.valeur;
          try { el.setSelectionRange(garde.debut, garde.fin); } catch (e) { /* un champ sans sélection */ }
        } else if (typeof el.select === "function" && el.type !== "range") el.select();
      }
    }
    if (r.message) toast(r.message, true);
    // la case allumée se voit (le tableau défile dans son cadre au téléphone)
    const cur = $("#bib-tableau .cur");
    if (cur) cur.scrollIntoView({ block: "nearest", inline: "nearest" });
    if (r.editeur) monterEditeur(r);
  }
  async function monterEditeur(r) {
    const coque = $("#bib-tableau [data-sq-editeur]");
    if (!coque) return;
    let m;
    try { m = await import("./sections_editeur.js"); } catch (e) { toast("L'éditeur de section ne se charge pas", true); return; }
    if ((signal && signal.aborted) || !coque.isConnected || editeur) return;
    editeur = m.monterEditeur({ coque, reponse: r, toast, telecharger, signal, plein: page,
      demander: (p, o) => demander(courante, p, o).then((x) => {
        if (x && x.ok && !(signal && signal.aborted)) { params[courante] = x.params; derniere = x; apres(x); }
        return x;
      }) });
  }

  // ------------------------------------------------------------------ la sélection dans un tableau
  // Un tableau à double entrée (data-axes="lc" sur la <table>, posé par le moteur) montre sa sélection sur ses DEUX axes :
  // la ligne (tr.on), la colonne (th.on dans l'en-tête, td.col dans le corps) et leur intersection (td.cur). Le moteur
  // n'allume que la case ; la colonne se retrouve ici, rowspan et colspan compris, avec les classes de la feuille
  // partagée (css/bibliotheque.css). « l » seul : la ligne ; « c » seul : la colonne.
  function positions(table) {
    const occ = [], pos = new Map();
    [...table.rows].forEach((tr, i) => {
      occ[i] = occ[i] || [];
      let c = 0;
      for (const cell of tr.cells) {
        while (occ[i][c]) c++;
        const rs = Math.max(1, cell.rowSpan || 1), cs = Math.max(1, cell.colSpan || 1);
        for (let a = 0; a < rs; a++) { occ[i + a] = occ[i + a] || []; for (let b = 0; b < cs; b++) occ[i + a][c + b] = cell; }
        pos.set(cell, { r: i, c, cs });
        c += cs;
      }
    });
    return pos;
  }
  function surligner(cadre) {
    for (const table of cadre.querySelectorAll("table[data-axes]")) {
      const cur = table.querySelector("tbody .cur");
      if (!cur) continue;
      const axes = table.dataset.axes;
      cur.setAttribute("aria-current", "true");
      if (axes.includes("l")) cur.closest("tr")?.classList.add("on");
      if (!axes.includes("c")) continue;
      const pos = positions(table), p = pos.get(cur);
      if (!p) continue;
      for (const [cell, q] of pos) {
        if (cell === cur || q.c > p.c || q.c + q.cs <= p.c) continue;
        if (cell.closest("thead")) { if (cell.colSpan <= 1) cell.classList.add("on"); }
        else if (cell.tagName === "TD") cell.classList.add("col");
      }
    }
  }
  // Un bloc REPLIABLE d'une fiche (domaine de validité, conventions, légende : api_web/biblio_formulaire.repli) — fermé à
  // l'écran, son bouton l'ouvre (aria-expanded) ; la feuille d'impression le montre toujours en entier
  function ouvrirRepli(bloc, ouvert) {
    const b = bloc.querySelector("[data-replier]"), c = bloc.querySelector(".fo-repli-c");
    if (b) b.setAttribute("aria-expanded", ouvert ? "true" : "false");
    if (c) c.hidden = !ouvert;
    bloc.classList.toggle("ouvert", ouvert);
  }
  // Le CLAVIER : un tableau de la bibliothèque est UN arrêt de tabulation (la sélection, sinon sa première case), et les
  // flèches vont d'une case qui se clique à la voisine (les lignes d'une liste, comme les profilés, de ligne en ligne) ;
  // Entrée ou Espace la choisit, comme un clic.
  const NAVIGABLES = "table.bib-tab [data-sel]";
  function rendreNavigable(cadre) {
    for (const table of cadre.querySelectorAll("table.bib-tab")) {
      const items = [...table.querySelectorAll("[data-sel]")].filter((el) => el.closest("table") === table);
      if (!items.length) continue;
      const depart = items.find((el) => el.matches(".cur, tr.on")) || items.find((el) => el.closest("tbody")) || items[0];
      for (const el of items) el.setAttribute("tabindex", el === depart ? "0" : "-1");
    }
  }
  function voisin(el, touche) {
    const table = el.closest("table");
    const items = [...table.querySelectorAll("[data-sel]")].filter((x) => x.closest("table") === table);
    if (el.tagName === "TR") {
      const lignes = items.filter((x) => x.tagName === "TR");
      const i = lignes.indexOf(el);
      if (touche === "ArrowDown") return lignes[i + 1] || null;
      if (touche === "ArrowUp") return lignes[i - 1] || null;
      if (touche === "Home") return lignes[0];
      if (touche === "End") return lignes[lignes.length - 1];
      return null;
    }
    const cases = items.filter((x) => x.tagName !== "TR");
    const pos = positions(table), p = pos.get(el);
    if (!p) return null;
    const memeLigne = cases.filter((x) => pos.get(x)?.r === p.r).sort((a, b) => pos.get(a).c - pos.get(b).c);
    const j = memeLigne.indexOf(el);
    if (touche === "ArrowRight") return memeLigne[j + 1] || null;
    if (touche === "ArrowLeft") return memeLigne[j - 1] || null;
    if (touche === "Home") return memeLigne[0];
    if (touche === "End") return memeLigne[memeLigne.length - 1];
    if (touche !== "ArrowDown" && touche !== "ArrowUp") return null;
    // la case de la même colonne dans la ligne suivante (ou précédente) qui en a une
    const sens = touche === "ArrowDown" ? 1 : -1;
    const candidates = cases.filter((x) => { const q = pos.get(x); return q && (q.r - p.r) * sens > 0 && q.c <= p.c && p.c < q.c + q.cs; });
    candidates.sort((a, b) => (pos.get(a).r - pos.get(b).r) * sens);
    return candidates[0] || null;
  }

  // Le HAUT d'une fiche choisie dans le tableau (data-voir-bloc="start", Résistance des barres) : quand elle est SOUS le
  // tableau (téléphone : la page défile ; cadre étroit : le cadre défile), son haut vient en tête de ce qui défile, s'il
  // n'est pas déjà dans le premier quart ; quand elle défile SEULE à côté du tableau (cadre large), rien ne bouge — elle
  // est neuve, donc en haut (data-defile). Sa marge haute (scroll-margin-top) la garde sous la barre collante.
  function montrerHaut(el) {
    if (getComputedStyle(el).overflowY !== "visible") return;
    const cadre = $("#bib-tableau");
    const defileCadre = getComputedStyle(cadre).overflowY !== "visible" && cadre.scrollHeight > cadre.clientHeight + 1;
    const marge = parseFloat(getComputedStyle(el).scrollMarginTop) || 0;
    const zone = defileCadre ? cadre.getBoundingClientRect() : { top: marge, height: window.innerHeight - marge };
    const t = el.getBoundingClientRect().top;
    if (t < zone.top - 1 || t > zone.top + zone.height * 0.25) el.scrollIntoView({ block: "start" });
  }

  function regler(cle, valeur) {
    (params[courante] || (params[courante] = {}))[cle] = valeur;
    return consulter();
  }

  // (01/12/2026) à la fermeture, le focus revient à ce qui a ouvert le volet — le bouton de la bande (« Agrandir la
  // fiche » d'un profilé, « Pourquoi ? ») : au clavier, on reprend où l'on était ; le tableau n'est pas relu, sa ligne
  // choisie et son défilement restent
  let ouvreur = null;
  function ouvrirPourquoi(on) {
    const etait = !pourquoi.hidden;
    if (on && !etait) ouvreur = document.activeElement;
    pourquoi.hidden = !on;
    if (page) document.documentElement.classList.toggle("volet-ouvert", on);
    if (on) $("#bib-pourquoi [data-fermer-pourquoi]")?.focus();
    else if (etait) {
      const cible = ouvreur && ouvreur.isConnected && racine.contains(ouvreur) ? ouvreur : $("#bib-bande [data-pourquoi]");
      ouvreur = null;
      if (cible && typeof cible.focus === "function") cible.focus({ preventScroll: true });
    }
  }

  // ------------------------------------------------------------------ les gestes
  // ------------------------------------------------------------------ glisser un élément du dessin
  // Un élément du dessin qui porte ``data-glisser`` se déplace au doigt ou à la souris. Le MOTEUR écrit dans cet attribut ce
  // que le geste règle : {x: {param: valeur de départ…}, y: {…}, ech (unités du dessin par unité du paramètre), pas, min,
  // max, sy (−1 si l'axe y du paramètre monte), unite}. Pendant le geste l'élément suit (transform) et une étiquette dit la
  // valeur ; au lâcher, les paramètres sont réglés et la rubrique relue. Ce fichier ne sait rien de ce qui est dessiné.
  let glisse = null, avalerClic = false;
  function deplacement(ev) {
    const { d, kx, ky } = glisse;
    const pas = d.pas || 0.01;
    const borne = (vals, delta) => {
      if (!vals.length) return 0;
      if (d.min !== null && d.min !== undefined) delta = Math.max(delta, d.min - Math.min(...vals));
      if (d.max !== null && d.max !== undefined) delta = Math.min(delta, d.max - Math.max(...vals));
      return delta;
    };
    const dx = borne(Object.values(d.x || {}), Math.round(((ev.clientX - glisse.x0) * kx / d.ech) / pas) * pas);
    const dy = borne(Object.values(d.y || {}), Math.round(((ev.clientY - glisse.y0) * ky / d.ech) * (d.sy || 1) / pas) * pas);
    return { dx: d.x ? dx : 0, dy: d.y ? dy : 0 };
  }
  const arrondi = (v) => Math.round(v * 1e6) / 1e6;
  racine.addEventListener("pointerdown", (ev) => {
    const g = ev.target.closest && ev.target.closest("#bib-tableau [data-glisser]");
    if (!g || ev.button > 0) return;
    let d = null;
    try { d = JSON.parse(g.dataset.glisser); } catch (e) { d = null; }
    const svg = g.ownerSVGElement;
    const m = svg && svg.getScreenCTM();
    if (!d || !m || !d.ech) return;
    glisse = { g, d, svg, x0: ev.clientX, y0: ev.clientY, kx: 1 / m.a, ky: 1 / m.d, id: ev.pointerId, bouge: false, etiquette: null, base: g.getAttribute("transform") || "" };
    try { g.setPointerCapture(ev.pointerId); } catch (e) { /* pointeur déjà relâché */ }
    ev.preventDefault();
  }, { signal });
  racine.addEventListener("pointermove", (ev) => {
    if (!glisse || ev.pointerId !== glisse.id) return;
    const { dx, dy } = deplacement(ev);
    if (!glisse.bouge && dx === 0 && dy === 0) return;
    const { g, d, svg } = glisse;
    if (!glisse.bouge) {
      glisse.bouge = true;
      g.classList.add("glisse");
      glisse.etiquette = document.createElementNS("http://www.w3.org/2000/svg", "text");
      glisse.etiquette.setAttribute("class", "glis-t");
      svg.appendChild(glisse.etiquette);
    }
    g.setAttribute("transform", `${glisse.base} translate(${dx * d.ech} ${dy * d.ech * (d.sy || 1)})`.trim());
    const fr = (v) => String(arrondi(v)).replace(".", ",");
    const txt = [...Object.values(d.x || {}).map((v) => fr(v + dx)), ...Object.values(d.y || {}).map((v) => fr(v + dy))].join(" ; ") + (d.unite ? ` ${d.unite}` : "");
    const p = svg.createSVGPoint();
    p.x = ev.clientX; p.y = ev.clientY;
    const q = p.matrixTransform(svg.getScreenCTM().inverse());
    glisse.etiquette.textContent = txt;
    glisse.etiquette.setAttribute("x", q.x);
    glisse.etiquette.setAttribute("y", q.y - 14);
  }, { signal });
  function finGlisser(ev, annule) {
    if (!glisse || ev.pointerId !== glisse.id) return;
    const { g, d, bouge, etiquette, base } = glisse;
    const { dx, dy } = annule ? { dx: 0, dy: 0 } : deplacement(ev);
    glisse = null;
    g.classList.remove("glisse");
    if (etiquette) etiquette.remove();
    if (!bouge) return;
    avalerClic = true;
    setTimeout(() => { avalerClic = false; }, 0);
    if (dx === 0 && dy === 0) { if (base) g.setAttribute("transform", base); else g.removeAttribute("transform"); return; }
    const p = params[courante] || (params[courante] = {});
    for (const [k, v] of Object.entries(d.x || {})) p[k] = arrondi(v + dx);
    for (const [k, v] of Object.entries(d.y || {})) p[k] = arrondi(v + dy);
    if (d.sel && typeof d.sel === "object") Object.assign(p, d.sel);
    consulter();
  }
  racine.addEventListener("pointerup", (ev) => finGlisser(ev, false), { signal });
  racine.addEventListener("pointercancel", (ev) => finGlisser(ev, true), { signal });

  racine.addEventListener("click", (ev) => {
    if (avalerClic) return;                    // le clic qui clôt un glisser n'est pas un clic
    if (ev.target.closest("[data-imprimer]")) { window.print(); return; }
    // un bloc repliable : ouvert ou fermé d'un clic (Entrée ou Espace au clavier : c'est un bouton), et il le reste
    const rep = ev.target.closest("[data-replier]");
    if (rep) {
      const bloc = rep.closest("[data-repli]");
      if (bloc) {
        const ouvert = rep.getAttribute("aria-expanded") !== "true";
        ouvrirRepli(bloc, ouvert);
        if (ouvert) repliOuverts.add(bloc.dataset.repli); else repliOuverts.delete(bloc.dataset.repli);
      }
      return;
    }
    // « Lien direct » d'une fiche : son adresse se copie ; sans presse-papiers, elle se dit. Elle est relative à la racine
    // du site, où sont les pages (ce script est dans js/, comme app.js et sa RACINE) — sans lire location : un écran ne
    // la lit pas (tests/test_app_navigation.py)
    const copie = ev.target.closest("[data-copier]");
    if (copie) {
      const u = new URL(copie.dataset.copier, new URL("../", import.meta.url)).href;
      const dire = () => toast(`Lien de la fiche : ${u}`);
      if (navigator.clipboard && window.isSecureContext) navigator.clipboard.writeText(u).then(() => toast("Lien de la fiche copié"), dire);
      else dire();
      return;
    }
    // un clic hors d'un menu déroulant de la barre le referme
    racine.querySelectorAll("#bib-barre details[data-garde][open]").forEach((d) => { if (!d.contains(ev.target)) d.open = false; });
    const m = ev.target.closest(".bib-m[data-rubrique]");
    if (m) { courante = m.dataset.rubrique; consulter(); return; }
    // un bouton qui porte une valeur (segments, pastilles) : le paramètre est celui du bloc qui le contient
    const seg = ev.target.closest(".bib-barre [data-param] button[data-valeur], #bib-tableau [data-param] button[data-valeur]");
    if (seg) { regler(seg.closest("[data-param]").dataset.param, seg.dataset.valeur); return; }
    // ce qui porte des paramètres à régler (data-sel) : une case du tableau, son en-tête (le tri de l'acier), sa ligne
    // (un profilé), un bouton de la bande (« Ouvrir » le plus léger)
    // … et, dans le cadre d'un outil (Bibliothèque Autres), un bouton ou une pièce du dessin
    const td = ev.target.closest("#bib-tableau [data-sel], #bib-bande [data-sel]");
    if (td) {
      let sel = null;
      try { sel = JSON.parse(td.dataset.sel); } catch (e) { sel = null; }
      // data-voir : ce que le clic doit MONTRER une fois la réponse posée (une pièce choisie sur le dessin d'une section :
      // son panneau, qui est sous le dessin au téléphone)
      const voir = td.dataset.voir;
      // data-voir-bloc="start" (Résistance des barres) : montrer le HAUT de ce qu'on a choisi — la fiche, sa désignation et
      // ses valeurs —, là où elle est sous le tableau (téléphone, cadre étroit) ; à côté du tableau, elle est déjà là
      const haut = td.dataset.voirBloc === "start";
      if (sel && typeof sel === "object") {
        Object.assign(params[courante] || (params[courante] = {}), sel);
        consulter().then((r) => {
          const el = r && voir ? racine.querySelector(`#bib-tableau ${voir}`) : null;
          if (el && haut) montrerHaut(el);
          else if (el) el.scrollIntoView({ block: "nearest" });
        });
      }
      return;
    }
    if (ev.target.closest("[data-pourquoi]")) { ouvrirPourquoi(true); return; }
    if (ev.target.closest("[data-fermer-pourquoi]") || ev.target === pourquoi) ouvrirPourquoi(false);
  }, { signal });
  racine.addEventListener("change", (ev) => {
    // (un champ du CADRE règle son paramètre comme un champ de la barre : les charges d'une poutre, les éléments d'une section)
    const el = ev.target.closest(".bib-barre [data-param], #bib-tableau [data-param]");
    if (!el) return;
    if (el.type === "checkbox") regler(el.dataset.param, el.checked ? "1" : "0");
    else regler(el.dataset.param, el.value);
  }, { signal });
  racine.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter" && ev.target.matches(".bib-barre input[data-param], #bib-tableau input[data-param]")) { ev.target.blur(); return; }
    // les flèches d'une case du tableau à la voisine (le focus seul ; Entrée ou Espace choisit)
    if (["ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight", "Home", "End"].includes(ev.key) && ev.target.matches(`#bib-tableau ${NAVIGABLES}`)) {
      const v = voisin(ev.target, ev.key);
      if (v) {
        ev.preventDefault();
        ev.target.setAttribute("tabindex", "-1");
        v.setAttribute("tabindex", "0");
        v.focus();
        v.scrollIntoView({ block: "nearest", inline: "nearest" });
      }
      return;
    }
    // une ligne ou un bouton du cadre qui se clique se valide aussi au clavier
    if ((ev.key === "Enter" || ev.key === " ") && ev.target.matches("#bib-tableau [data-sel][tabindex]")) {
      ev.preventDefault();
      ev.target.dispatchEvent(new MouseEvent("click", { bubbles: true }));      // (une pièce d'un dessin SVG n'a pas de méthode click)
      return;
    }
    // Échap referme « Pourquoi ? » d'abord, puis un menu déroulant ouvert de la barre (le focus revient à son bouton) ;
    // l'hôte ne voit pas ces Échap-là (il refermerait son panneau en même temps)
    if (ev.key === "Escape" && !pourquoi.hidden) { ev.stopPropagation(); ouvrirPourquoi(false); return; }
    const menu = ev.key === "Escape" ? racine.querySelector("#bib-barre details[data-garde][open]") : null;
    if (menu) { ev.stopPropagation(); menu.open = false; menu.querySelector("summary")?.focus(); }
  }, { signal });
  // un champ reçoit le focus : son cadre le montre (comme les champs de l'établi)
  racine.addEventListener("focusin", (ev) => { const f = ev.target.closest(".bib-barre .field, #bib-tableau .field"); if (f) f.classList.add("focus"); }, { signal });
  racine.addEventListener("focusout", (ev) => { const f = ev.target.closest(".bib-barre .field, #bib-tableau .field"); if (f) f.classList.remove("focus"); }, { signal });

  return {
    consulter,
    // ouvrir une rubrique avec des paramètres donnés (l'adresse de la page) ; sans rubrique, la courante
    ouvrir(k, p) { if (k) courante = k; if (p) params[courante] = { ...p }; return consulter(); },
    // oublier les paramètres visités ET la rubrique : la prochaine consultation repart de ce que l'hôte décide (le
    // préremplissage d'une note, et la rubrique que son module ouvre d'abord)
    oublier() { for (const k of Object.keys(params)) delete params[k]; derniere = null; courante = null; },
    rubrique: () => courante,
    derniere: () => derniere,
    pourquoi: ouvrirPourquoi,
    pourquoiOuvert: () => !pourquoi.hidden,
  };
}
