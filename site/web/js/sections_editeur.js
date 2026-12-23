// L'ÉDITEUR « Section quelconque » (bibliotheque-autres?rubrique=sections ; spec RS7 « crayon et cotes vivantes ») :
// l'état, les quatre outils (Ajouter, Couper, Enlever, Répéter), la sélection et sa mini-barre, la proposition
// « ✓ ×3 autour du centre », la saisie des cotes (le pavé du site au doigt, un champ sur place à la souris), la pile
// d'annulation, la ligne de commande et les raccourcis du PC. Le MOTEUR (Python : api_web/biblio_sections*) calcule et
// nomme tout — la scène, les cotes, les accroches, les résultats, les phrases ; ce fichier choisit, compose et envoie.
//
// LE MONTAGE (js/biblio.js l'importe quand une réponse porte « editeur ») :
//   monterEditeur({ coque, demander, toast, signal, telecharger, reponse, plein }) → { appliquer(r), fermer(), vivant() }
//     coque        l'élément [data-sq-editeur] que le moteur a rendu dans #bib-tableau
//     demander(p)  → Promise de la réponse « consulter » de la rubrique (l'hôte y écrit l'adresse : r.params)
//     toast        la ligne brève du site (#toast) ; telecharger(nom, {base64}, type) : la note PDF
//     signal       l'AbortSignal de l'écran ; reponse : la première réponse (déjà reçue par l'hôte)
//     plein        vrai sur la page (body[data-sq-plein] range la bande du site) ; faux dans le panneau d'une note
//
// LES REQUÊTES (une par validation : un relâcher, une saisie validée, une puce, ✓ — jamais pendant un glisser) :
//   params = { vue: "calculer", suite: 1, d: <document à calculer, JSON base64url>,
//              apercu: <document VALIDÉ> (facultatif : d est alors un brouillon, la réponse est provisoire et
//                                        l'adresse garde le document validé),
//              agir: { type, … } (facultatif : une édition que le moteur fait sur d, voir AGIR plus bas),
//              quoi: "note_pdf" (facultatif) }
//   La réponse : r.params = { vue, d } (l'hôte l'écrit dans l'adresse) ; r.editeur = { document, d, apercu, scene, vue:
//   {boite}, resultats, cotes, accroches: {points, droites}, suggestions, liens, signalements, note_possible, migration,
//   objets, ouvrir, message, fichier, completions }.
//   Au-delà de 300 ms d'attente, la coque porte aria-busy="true" ; une requête d'aperçu dépassée n'est pas posée.
//
// AGIR : { type: "cote", cle, valeur } · { type: "choix", cle, groupe, valeur } · { type: "repeter", objet, mode:
//   "miroir" | "polaire" | "lineaire" } · { type: "detacher", objet } · { type: "tourner", objet, centre, angle } ·
//   { type: "miroir", objet } · { type: "supprimer", objet } · { type: "cintrer", objet, arete, point, tolerance } ·
//   { type: "exemple", cle } · { type: "vider" } ·
//   { type: "unite" } · { type: "rho", valeur } · { type: "commande", texte } · { type: "completer", texte }.
//
// Le DOM n'est lu que par les sélecteurs data-sq-* et les identifiants #sq-* de la coque (spec § 14).
import { monterPave, finir } from "./pave.js";
import { esc } from "./commun.js";
import { creerVue } from "./sections_vue.js";
import { creerApercu } from "./sections_apercu.js";
import { cablerGestes, accrocherPoint, objetsSous, TOLERANCE_DOIGT, TOLERANCE_SOURIS, PROCHES_PX } from "./sections_gestes.js";
import { accrocherAngle } from "./plan.js";

const OCCUPE_MS = 300;                   // au-delà, les résultats se grisent (aria-busy)
const PILE_MAX = 100;                    // pas d'annulation gardés
const INVITE_MS = 2000;                  // l'invite d'un outil, 2 s
const LIGNE_BREVE_MS = 2000;             // « Annulé : … »
const ELARGIR_POSE = 1.6;                // la pose : la vue montre un carré de 1,6 × la section, centré sur elle
const ANGLES_TRAIT = [0, 30, 45, 60, 90, 120, 135, 150, 180, -30, -45, -60, -90, -120, -135, -150];
const ANGLES_RONDS = Array.from({ length: 24 }, (_, i) => i * 15 - 165);       // l'entaille et la rotation : 15°
const VOLETS = "stab.sections.volets";   // les volets Détails et Opérations ouverts (localStorage)
const INVITES = { ajouter: "Choisissez la forme", couper: "Tracez le trait", enlever: "Touchez la paroi ou la pièce", repeter: "Touchez une pièce" };

// le document en base64url (le moteur le relit : rdm/section_document.lire)
export function encoder(doc) {
  const o = new TextEncoder().encode(JSON.stringify(doc));
  let b = "";
  for (let i = 0; i < o.length; i += 0x8000) b += String.fromCharCode.apply(null, o.subarray(i, i + 0x8000));
  return btoa(b).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}
// un texte tapé, lu comme un nombre (la virgule est la décimale) : pour comparer aux bornes que le moteur donne
const lireNombre = (t) => { const v = parseFloat(String(t).replace(/\s| /g, "").replace(",", ".").replace("−", "-")); return Number.isFinite(v) ? v : null; };
const copie = (o) => JSON.parse(JSON.stringify(o));
// (lot DH, étape 4, P11, K4.7) le libellé d'un bouton de taille : sa famille et la taille qu'il ÉCRIT (« CHS 114,3×6,3 », la
// désignation écrite par le serveur, ``designation.ecrite``) — jamais la clé du catalogue (« CHS 114.3x6.3 », data-sq-profil)
const libelleProfil = (b) => `${b.closest("[data-sq-tailles]")?.dataset.sqTailles || ""} ${b.textContent.trim()}`.trim();
const fr = (v, nd = 1) => (Math.round(v * 10 ** nd) / 10 ** nd).toString().replace(".", ",").replace("-", "−");

export function monterEditeur({ coque, demander, toast = () => {}, signal = null, telecharger = null, reponse = null, plein = true }) {
  const arret = new AbortController();
  const sig = arret.signal;
  if (signal) { if (signal.aborted) arret.abort(); else signal.addEventListener("abort", () => arret.abort(), { once: true, signal: sig }); }
  const $ = (s) => coque.querySelector(s);
  const zone = $("[data-sq-zone]"), svg = $("svg[data-sq-dessin]"), scene = $("g[data-sq-scene]"), calque = $("g[data-sq-apercu]");
  const barre = $("[data-sq-barre]"), resultats = $("#sq-resultats"), formes = $("#sq-formes"), mini = $("#sq-minibarre");
  const bulle = $("#sq-suggestion"), lequel = $("#sq-lequel"), invite = $("#sq-invite"), cmd = $("#sq-commande"), feuille = $("#sq-saisie");
  const menu = $("[data-sq-menu]"), boutonMenu = $('[data-sq-act="menu"]'), boutonPdf = $('[data-sq-act="note_pdf"]');
  const table = $("#sq-sommets");
  // les bulles ne sont pas le dessin : les gestes du dessin les laissent à leurs clics
  for (const x of [formes, mini, bulle, lequel, cmd, invite, table]) if (x) x.classList.add("sq-ui");

  const E = {
    doc: { version: 2, objets: [] }, d: "", ed: null, aff: null, provisoire: false,
    pile: [], ip: -1, outil: "aucun", etat: "vide", sel: null, selCopie: 0, brouillon: null, saisie: null, sugg: null,
    refusees: new Set(), expl: null, active: null, type: "mouse", vueFaite: false, migrationDite: false, sommets: null,
    dernieres: { tube: { d: "", t: "" }, plat: { b: "", h: "" }, rond: { d: "" }, famille: "HEA", entaille: "" },
    souris: null,
  };
  const vue = creerVue({ zone, svg, pastilles: $("[data-sq-pastilles]"), signal: sig, surChangement: () => surVue() });
  const apercu = creerApercu({ svg, calque, vue, loupe: $("#sq-loupe"), zone });
  if (plein) document.body.setAttribute("data-sq-plein", "");
  sig.addEventListener("abort", () => {
    if (plein) document.body.removeAttribute("data-sq-plein");
    if (E.pave) E.pave.fermer();
    clearTimeout(minuterieOccupe); clearTimeout(minuterieInvite);
  }, { once: true });

  // ================================================================ les requêtes
  let file = Promise.resolve(), numero = 0, dernier = 0, attente = 0, minuterieOccupe = 0;
  function occuper(n) {
    attente += n;
    if (attente > 0 && !minuterieOccupe) minuterieOccupe = setTimeout(() => { if (attente > 0) coque.setAttribute("aria-busy", "true"); }, OCCUPE_MS);
    if (attente <= 0) { attente = 0; clearTimeout(minuterieOccupe); minuterieOccupe = 0; coque.removeAttribute("aria-busy"); }
  }
  // construire() rend les paramètres AU MOMENT de partir (ils lisent le dernier document validé) ; sorte : « valide »
  // (empilée), « pile » (annuler, rétablir), « apercu » (provisoire), « completer », « note »
  function envoyer(construire, { sorte = "valide", libelle = "", apres = null } = {}) {
    const n = ++numero;
    if (sorte !== "completer") dernier = n;
    const tache = file.then(async () => {
      if (sig.aborted || (sorte === "apercu" && n !== dernier)) return null;
      const p = construire();
      if (!p) return null;
      occuper(1);
      try {
        // (la note PDF : le travailleur charge d'abord le paquet de la note — js/travailleur.js, « note »)
        const r = await demander({ vue: "calculer", suite: 1, cadre: cadreDessin(), ...p }, sorte === "note" ? { note: true } : undefined);
        if (sig.aborted) return null;
        if (!r || !r.ok || !r.editeur) {
          toast(`Le moteur a refusé : ${r && r.erreur ? r.erreur : "pas de réponse"}`, true);
          if (r && r.trace) console.error(r.trace);
          return null;
        }
        if (sorte === "completer" || sorte === "note") return r.editeur;
        if (sorte === "apercu" && n !== dernier) return null;
        recevoir(r.editeur, sorte, libelle);
        if (apres) apres(r.editeur);
        return r.editeur;
      } catch (e) {
        if (!(e && e.name === "EcranFerme")) toast(`Le moteur a refusé : ${e && e.message ? e.message : e}`, true);
        return null;
      } finally { occuper(-1); }
    });
    file = tache.catch(() => null);
    return tache;
  }
  // la place du dessin (px) et la taille du texte : la scène du moteur y pose ses étiquettes sans chevauchement
  function cadreDessin() {
    const z = zone.getBoundingClientRect();
    return [Math.round(z.width) || 390, Math.round(z.height) || 627, E.type === "mouse" || E.type === "clavier" ? 13 : 16];
  }
  const valider = (doc, libelle, extra = {}, apres = null) => envoyer(() => ({ d: encoder(doc), ...extra }), { libelle, apres });
  const agir = (a, libelle, apres = null) => envoyer(() => ({ d: E.d, agir: a }), { libelle, apres });
  const previsualiser = (doc, extra = {}, apres = null) => envoyer(() => ({ d: encoder(doc), apercu: E.d, ...extra }), { sorte: "apercu", apres });

  function recevoir(ed, sorte, libelle) {
    if (sorte === "apercu") { afficher(ed, true); return; }
    E.doc = ed.document;
    E.d = ed.d;
    // (la fiche « Formules de section » emporte la section : son onglet « Calculer » la rouvre telle quelle)
    const lienFiche = $('[data-sq-act="formules"]');
    if (lienFiche) lienFiche.setAttribute("href", `bibliotheque-autres?rubrique=sections&vue=formulaire&fiche=formules${E.doc.objets.length ? `&d=${E.d}` : ""}`);
    E.ed = ed;
    if (sorte === "valide") {
      E.pile = E.pile.slice(0, E.ip + 1);
      E.pile.push({ d: ed.d, libelle });
      if (E.pile.length > PILE_MAX) E.pile.shift();
      E.ip = E.pile.length - 1;
    }
    afficher(ed, false);
  }

  // ================================================================ l'affichage d'une réponse
  function afficher(ed, provisoire) {
    E.aff = ed;
    E.provisoire = provisoire;
    scene.innerHTML = ed.scene || "";
    // (un aperçu ne recadre pas la vue : la boîte de la section coupée ne compte pas la chute, et la vue entière se
    //  resserrait sur ce qui reste — au PC, l'aile haute du HEA hachurée sortait du dessin avant ✓, vu le 07/12/2026 ;
    //  le recadrage demandé après une pièce neuve attend la réponse validée suivante)
    if (!provisoire) {
      if (!E.vueFaite || !E.doc.objets.length) { vue.poserBoite(ed.vue.boite, true); E.vueFaite = E.doc.objets.length > 0; }
      else vue.poserBoite(ed.vue.boite);
    } else vue.appliquer();                 // (la même vue : les textes et repères à taille d'écran de la scène neuve s'y ajustent)
    // (une pièce qui suit le pointeur avant son dépôt : l'aperçu ne sert qu'à la dessiner — ses chiffres seraient ceux de
    //  sa place de départ, pas de celle qu'on vise ; les résultats ne bougent qu'au dépôt, vu le 07/12/2026)
    const pose = provisoire && E.brouillon && (E.brouillon.sorte === "pose" || E.brouillon.sorte === "copie");
    if (!pose) {
      resultats.innerHTML = ed.resultats || "";
      resultats.toggleAttribute("data-sq-provisoire", provisoire);
    }
    const poignee = resultats.querySelector('[data-sq-act="feuille"]');
    if (poignee) poignee.setAttribute("aria-expanded", String(resultats.hasAttribute("data-sq-feuille")));
    rouvrirVolets();
    if (!provisoire) {
      const sigs = ed.signalements || [];
      coque.toggleAttribute("data-sq-signal", sigs.some((s) => s.zone));
      if (boutonPdf) boutonPdf.setAttribute("aria-disabled", ed.note_possible ? "false" : "true");
      if (boutonPdf) boutonPdf.title = ed.note_possible ? "" : (sigs[0] ? sigs[0].message : "Section vide");
    }
    if (E.sel !== null && !(ed.objets || []).some((o) => o.objet === E.sel)) E.sel = null;
    marquerSelection();
    if (E.expl) expliquer(E.expl, true);
    if (!provisoire) proposer(ed.suggestions || []);
    const vide = !(E.doc.objets || []).length;
    if (vide && !E.brouillon) { E.sel = null; entrer("vide"); }
    else if (E.etat === "vide") entrer(E.sel !== null ? "selection" : "repos");
    etatBarre();
    pastilles();
    placerBulles();
    if (!provisoire && ed.ouvrir) requestAnimationFrame(() => ouvrirSaisie(ed.ouvrir, E.type));
    if (ed.message) toast(ed.message);
    if (ed.migration && !E.migrationDite) { E.migrationDite = true; toast(ed.migration, false, 6000); }
    // un signalement se dit une fois, en ligne brève (une section vide à l'ouverture n'en est pas un)
    for (const s of ed.signalements || []) {
      if (provisoire || s.niveau === "information" || s.niveau === "info" || !s.message || (s.code === "section_vide" && vide)) continue;
      if (["section_vide", "forme_invalide", "contour_recoupe", "cible_absente", "lien_rompu"].includes(s.code)) { toast(s.message, true); break; }
    }
  }
  function surVue() {
    apercu.surVue();
    placerBulles();
    if (E.expl) { encart(); degager(); }
  }
  // les volets gardent leur état (localStorage, entouré de try/catch : navigation privée, stockage refusé)
  function rouvrirVolets() {
    let ouverts = [];
    try { ouverts = JSON.parse(localStorage.getItem(VOLETS) || "[]"); } catch (e) { ouverts = []; }
    for (const d of resultats.querySelectorAll("details[data-sq-pli]")) d.open = ouverts.includes(d.dataset.sqPli);
  }
  resultats.addEventListener("toggle", (ev) => {
    const d = ev.target;
    if (!d.matches || !d.matches("details[data-sq-pli]")) return;
    try {
      const o = new Set(JSON.parse(localStorage.getItem(VOLETS) || "[]"));
      if (d.open) o.add(d.dataset.sqPli); else o.delete(d.dataset.sqPli);
      localStorage.setItem(VOLETS, JSON.stringify([...o]));
    } catch (e) { /* stockage indisponible : l'état reste celui de la page */ }
  }, { capture: true, signal: sig });

  // ================================================================ les états, la barre, l'invite
  function entrer(etat) {
    E.etat = etat;
    coque.dataset.sqEtat = etat;
    // (le choix de forme : section vide, ou Ajouter armé — pas pendant la pose d'une pièce, la copie, le contour)
    formes.hidden = !(etat === "vide" || (E.outil === "ajouter" && !E.brouillon));
    formes.dataset.sqPlace = etat === "vide" ? "centre" : "barre";
    if (etat !== "vide" && E.outil !== "ajouter") montrerFamilles(false);
  }
  function armer(outil) {
    if (E.saisie) fermerSaisie(false);
    abandonnerBrouillon();
    cacherLequel();
    E.outil = outil;
    coque.dataset.sqOutil = outil;
    for (const b of barre.querySelectorAll("[data-sq-outil]")) b.setAttribute("aria-pressed", b.dataset.sqOutil === outil ? "true" : "false");
    if (outil !== "aucun") { E.sel = null; E.active = null; marquerSelection(); fermerExplication(); inviter(INVITES[outil]); entrer("outil"); }
    else entrer(E.doc.objets.length ? (E.sel !== null ? "selection" : "repos") : "vide");
    pastilles();
    placerBulles();
  }
  function etatBarre() {
    const vide = !E.doc.objets.length;
    for (const k of ["couper", "enlever", "repeter"]) { const b = barre.querySelector(`[data-sq-outil="${k}"]`); if (b) b.setAttribute("aria-disabled", vide ? "true" : "false"); }
    const a = barre.querySelector('[data-sq-act="annuler"]'), r = barre.querySelector('[data-sq-act="retablir"]'), v = barre.querySelector('[data-sq-act="vue"]');
    if (a) a.setAttribute("aria-disabled", E.ip > 0 ? "false" : "true");
    if (r) r.setAttribute("aria-disabled", E.ip < E.pile.length - 1 ? "false" : "true");
    if (v) { v.setAttribute("aria-disabled", vide ? "true" : "false"); v.toggleAttribute("data-sq-allume", !vue.estEntiere() && !vide); }
  }
  let minuterieInvite = 0;
  function inviter(texte, ms = INVITE_MS) {
    clearTimeout(minuterieInvite);
    if (!texte) { invite.hidden = true; return; }
    invite.textContent = texte;
    invite.hidden = false;
    if (ms) minuterieInvite = setTimeout(() => { invite.hidden = true; }, ms);
  }

  // ================================================================ les objets, la sélection
  const groupes = (id, copieK = null) => [...scene.querySelectorAll(`g[data-sq-objet="${id}"]` + (copieK === null ? "" : `[data-sq-copie="${copieK}"]`))];
  const objetDoc = (id, doc = E.doc) => (doc.objets || []).find((o) => o.id === id) || null;
  const infoObjet = (id) => (E.aff && (E.aff.objets || []).find((o) => o.objet === id)) || null;
  const nouvelId = (doc = E.doc) => Math.max(0, ...(doc.objets || []).map((o) => o.id)) + 1;
  function marquerSelection() {
    for (const g of scene.querySelectorAll("g[data-sq-objet][data-sq-sel]")) g.removeAttribute("data-sq-sel");
    if (E.sel !== null) for (const g of groupes(E.sel)) g.setAttribute("data-sq-sel", "");
  }
  // (copieK : l'instance touchée — une copie choisit l'original, mais « Détacher » rend la main à la copie touchée)
  function selectionner(id, copieK = 0) {
    fermerExplication();
    cacherLequel();
    E.sel = id;
    E.selCopie = id === null ? 0 : copieK;
    marquerSelection();
    entrer(id === null ? (E.doc.objets.length ? "repos" : "vide") : "selection");
    // la cote active (PC : des chiffres tapés la règlent) : la première cote de la sélection
    const premiere = id === null ? null : (E.aff.cotes || []).find((c) => c.objet === id && !c.cache && c.sorte !== "designation")
      || (E.aff.cotes || []).find((c) => c.objet === id && !c.cache);
    E.active = premiere ? premiere.cle : null;
    pastilles();
    placerBulles();
  }
  // les pastilles : les cotes au repos, et toutes celles de la sélection
  function pastilles() {
    const cotes = (E.aff && E.aff.cotes) || [];
    const sel = E.sel, sai = E.saisie && E.saisie.cle;
    vue.pastilles(cotes.filter((c) => !c.cache && (c.repos || c.objet === sel || c.cle === sai || (E.brouillon && E.brouillon.id === c.objet)))
      .map((c) => ({ ...c, actif: c.cle === sai, active: c.cle === E.active && !sai, sel: sel !== null && c.objet === sel })));
    if (E.expl) degager();
    // un contour choisi : une poignée au milieu de chaque arête (la tirer la cintre ; spec § 6.6), et sa table si ouverte
    const contour = sel !== null && (infoObjet(sel) || {}).forme === "contour" && !E.brouillon && E.outil === "aucun";
    apercu.cintres(contour ? cotes.filter((c) => c.objet === sel && c.arc).map((c) => ({ cle: c.cle, ...c.arc })) : []);
    rendreSommets();
  }
  // la table « Sommets » d'un contour (le seul tableau de saisie de l'éditeur, spec § 6.6) : une ligne par sommet, y et z
  // dans le repère de la section, puis le rayon de l'arête suivante ; chaque valeur ouvre la saisie de sa cote, et
  // « Suivant » parcourt la table (y → z → R → sommet suivant). Les textes sont ceux du moteur (cotes « sommet », « R »).
  function rendreSommets() {
    if (!table) return;
    const id = E.sommets;
    const voir = id !== null && id === E.sel && !E.saisie && (infoObjet(id) || {}).forme === "contour";
    if (!voir) { table.hidden = true; return; }
    const cs = ((E.aff && E.aff.cotes) || []).filter((c) => c.objet === id && (c.sorte === "sommet" || c.sorte === "rayon_arete"));
    const lignes = [];
    for (const c of cs) {
      const j = +c.cle.split(":")[1].slice(1);
      (lignes[j] = lignes[j] || []).push(`<button type="button" class="sq-mot sq-so-v" data-sq-mot="${esc(c.cle)}">${esc(c.texte)}</button>`);
    }
    table.dataset.sqPour = String(id);
    table.innerHTML = `<div class="sq-so-t"><b>Sommets</b><button type="button" class="sq-mb" data-sq-act="fermer_sommets" aria-label="Fermer">✕</button></div>`
      + lignes.map((l, j) => `<div class="sq-so-l"><span class="sq-so-n">${j + 1}</span>${l.join("")}</div>`).join("");
    table.hidden = false;
  }
  table && table.addEventListener("click", (ev) => {
    const m = ev.target.closest("[data-sq-mot]");
    if (m) { ouvrirSaisie(m.dataset.sqMot, ev.detail === 0 ? "clavier" : E.type); return; }
    if (ev.target.closest('[data-sq-act="fermer_sommets"]')) { E.sommets = null; rendreSommets(); placerBulles(); }
  }, { signal: sig });
  const cote = (cle) => ((E.aff && E.aff.cotes) || []).find((c) => c.cle === cle) || null;

  // ================================================================ la mini-barre, la proposition, « Lequel ? »
  function boutons(liste) {
    return liste.map(([act, texte, prim]) => `<button type="button" class="sq-mb${prim ? " sq-mb-prim" : ""}" data-sq-act="${act}">${texte}</button>`).join("");
  }
  function miniBarre() {
    const b = E.brouillon;
    if (b && b.sorte === "coupe") { mini.dataset.sqPour = String(b.id); mini.innerHTML = boutons([["valider", "✓ Couper", true], ["inverser", "⇄ Inverser"], ["abandonner", "✕"]]); return true; }
    if (b && b.sorte === "tourner") { mini.dataset.sqPour = String(b.objet); mini.innerHTML = boutons([["valider", `✓ Tourner ${fr(b.angle, 0)}°`, true], ["angle", "Angle…"], ["abandonner", "✕"]]); return true; }
    if (b && b.sorte === "contour") { mini.dataset.sqPour = "contour"; mini.innerHTML = boutons([["fermer", `Fermer · ${b.points.length} sommets`, true], ["abandonner", "✕"]]); return b.points.length > 0; }
    if (b && b.sorte === "repeter") { mini.dataset.sqPour = String(b.objet); mini.innerHTML = boutons([["sym", "Symétrique"], ["polaire", "Autour d'un centre"], ["ligne", "En ligne"], ["abandonner", "✕"]]); return true; }
    if (E.sel === null || E.etat === "saisie") return false;
    const o = infoObjet(E.sel);
    if (!o) return false;
    mini.dataset.sqPour = String(E.sel);
    const l = o.role === "coupe" ? [["inverser", "⇄ Inverser"], ["supprimer", "Supprimer"]]
      : o.role === "trou" ? [["repeter", "Répéter"], ["copier", "Copier"], ["supprimer", "Supprimer"]]
        : [["repeter", "Répéter"], ["miroir", "Miroir"], ["tourner", "Tourner"], ["copier", "Copier"], ["supprimer", "Supprimer"]];
    if (o.repete || o.lie) l.splice(l.length - 1, 0, ["detacher", "Détacher"]);
    if (o.forme === "contour") l.splice(l.length - 1, 0, ["sommets", "Sommets"]);
    mini.innerHTML = boutons(l);
    return true;
  }
  // une bulle près d'un objet, jamais dessus : dans le vide le plus proche — au-dessus de sa boîte, dessous, en haut ou en
  // bas du dessin ; on garde la place qui couvre le moins de matière, de pastilles et de G
  function poserPres(el, rectObjet) {
    const z = zone.getBoundingClientRect();
    el.style.transform = "";
    const w = el.offsetWidth, h = el.offsetHeight;
    const cx = rectObjet ? (rectObjet.left + rectObjet.right) / 2 - z.left : z.width / 2;
    const x = Math.min(Math.max(cx - w / 2, 6), Math.max(6, z.width - w - 6));
    const places = [];
    if (rectObjet) {
      const cy = Math.min(Math.max((rectObjet.top + rectObjet.bottom) / 2 - z.top - h / 2, 8), z.height - h - 8);
      places.push([x, rectObjet.top - z.top - h - 10], [x, rectObjet.bottom - z.top + 10], [rectObjet.left - z.left - w - 10, cy], [rectObjet.right - z.left + 10, cy]);
    }
    places.push([x, 8], [x, z.height - h - 8], [6, 8], [z.width - w - 6, 8], [6, z.height - h - 8], [z.width - w - 6, z.height - h - 8]);
    const mat = scene.querySelector("path[data-sq-matiere]");
    const inv = mat && mat.getScreenCTM() ? mat.getScreenCTM().inverse() : null;
    // (les cotes de l'objet choisi sont le geste suivant le plus probable : les couvrir coûte le plus cher)
    const genes = [...zone.querySelectorAll(".sq-pastille:not([hidden]) .sq-p, [data-sq-g] circle")]
      .map((e) => ({ r: e.getBoundingClientRect(), cout: e.closest(".sq-pastille[data-sq-sel]") ? 25 : 4 }));
    // les autres objets (leurs boîtes ; une coupe, trait « infini », n'en a pas d'utile)
    const objets = [...scene.querySelectorAll("g[data-sq-objet]:not([data-sq-role=\"coupe\"])")].map((g) => g.getBoundingClientRect())
      .filter((r) => r.width > 0 && r.width < 2 * z.width && r.height < 2 * z.height);
    const couvre = (r, px, py) => r.left < z.left + px + w && r.right > z.left + px && r.top < z.top + py + h && r.bottom > z.top + py;
    // (la part couverte de la boîte d'un objet : un objet caché en entier ne se touche plus)
    const part = (r, px, py) => {
      const l = Math.max(r.left, z.left + px), d = Math.min(r.right, z.left + px + w), t = Math.max(r.top, z.top + py), b = Math.min(r.bottom, z.top + py + h);
      return d > l && b > t ? ((d - l) * (b - t)) / Math.max(1, (r.right - r.left) * (r.bottom - r.top)) : 0;
    };
    let mieux = null;
    places.forEach(([px, py], rang) => {
      if (py < 4 || py + h > z.height - 4 || px < 0 || px + w > z.width) return;
      let note = rang * 0.01;
      for (let i = 0; i <= 4; i++) for (let j = 0; j <= 2; j++) {
        const qx = z.left + px + w * i / 4, qy = z.top + py + h * j / 2;
        if (inv && mat.isPointInFill(new DOMPoint(qx, qy).matrixTransform(inv))) note += 1;
      }
      for (const { r, cout } of genes) if (couvre(r, px, py)) note += cout;
      for (const r of objets) { const f = part(r, px, py); if (f > 0) note += 3 + 12 * f; }
      if (rectObjet && couvre(rectObjet, px, py)) note += 20;
      if (!mieux || note < mieux.note) mieux = { x: px, y: py, note };
    });
    el.style.transform = `translate(${Math.round(mieux ? mieux.x : x)}px, ${Math.round(mieux ? mieux.y : 8)}px)`;
  }
  // le point du trait de coupe le plus près du centre du dessin : la mini-barre s'y pose, au-dessus ou au-dessous du trait
  function rectTrait(b) {
    const o = objetDoc(b.id, b.doc);
    if (!o) return null;
    const f = o.forme, a = f.angle * Math.PI / 180, z = zone.getBoundingClientRect();
    const p0 = vue.versEcran(f.point[0], f.point[1]), u = [Math.cos(a), -Math.sin(a)];
    const t = (z.width / 2 - p0[0]) * u[0] + (z.height / 2 - p0[1]) * u[1];
    const x = z.left + p0[0] + t * u[0], y = z.top + p0[1] + t * u[1];
    return { left: x - 1, right: x + 1, top: y - 1, bottom: y + 1 };
  }
  function rectDe(liste) {
    let r = null;
    for (const g of liste) {
      const b = g.getBoundingClientRect();
      if (!b.width && !b.height) continue;
      r = r ? { left: Math.min(r.left, b.left), top: Math.min(r.top, b.top), right: Math.max(r.right, b.right), bottom: Math.max(r.bottom, b.bottom) } : { left: b.left, top: b.top, right: b.right, bottom: b.bottom };
    }
    return r;
  }
  function placerBulles() {
    const voir = miniBarre() && E.etat !== "saisie" && !(E.sugg && !bulle.hidden);
    mini.hidden = !voir;
    if (voir) {
      const b = E.brouillon;
      if (b && b.sorte === "coupe") poserPres(mini, rectTrait(b));
      else if (!b && E.sel !== null && (infoObjet(E.sel) || {}).role === "coupe") poserPres(mini, rectTrait({ id: E.sel, doc: E.doc }));
      else {
        // (un objet répété : la barre se pose près de l'ORIGINAL — c'est lui qui porte les cotes —, pas de toutes ses copies)
        const id = b && b.objet ? b.objet : E.sel;
        const g = b && b.sorte === "contour" ? [] : groupes(id, 0).length ? groupes(id, 0) : groupes(id);
        poserPres(mini, g.length ? rectDe(g) : null);
      }
    }
    if (E.sugg && !bulle.hidden) {
      const s = E.sugg.s;
      const g = groupes(s.objet, 0);
      poserPres(bulle, rectDe(g));
    }
    const v = barre.querySelector('[data-sq-act="vue"]');
    if (v) v.toggleAttribute("data-sq-allume", !vue.estEntiere() && !!E.doc.objets.length);
  }
  mini.addEventListener("click", (ev) => {
    const b = ev.target.closest("button[data-sq-act]");
    if (!b) return;
    const act = b.dataset.sqAct, id = E.sel;
    const br = E.brouillon;
    if (br && br.sorte === "coupe") { if (act === "valider") validerCoupe(); else if (act === "inverser") inverserCoupe(); else abandonnerBrouillon(true); return; }
    if (br && br.sorte === "tourner") {
      if (act === "valider") { const a = br.angle; abandonnerBrouillon(); agir({ type: "tourner", objet: br.objet, centre: br.pivot, angle: a }, `Tourner ${fr(a, 0)}°`); }
      else if (act === "angle") ouvrirSaisieLibre({ cle: "tour:angle", titre: "Tourner · angle", unite: "°", saisie: String(br.angle) }, (t) => { const v = lireNombre(t); if (v !== null) { br.angle = v; dessinerTour(); } });
      else abandonnerBrouillon(true);
      return;
    }
    if (br && br.sorte === "contour") { if (act === "fermer") fermerContour(); else abandonnerBrouillon(true); return; }
    if (br && br.sorte === "repeter") {
      const mode = { sym: "miroir", polaire: "polaire", ligne: "lineaire" }[act];
      abandonnerBrouillon();
      if (mode) agir({ type: "repeter", objet: br.objet, mode }, mode === "miroir" ? "Symétrique" : mode === "polaire" ? "Autour d'un centre" : "En ligne");
      return;
    }
    if (id === null) return;
    const nom = (infoObjet(id) || {}).nom || "";
    if (act === "supprimer") { E.sel = null; agir({ type: "supprimer", objet: id }, `Supprimer ${nom}`); }
    else if (act === "detacher") detacher(id);
    else if (act === "miroir") agir({ type: "miroir", objet: id }, `Miroir ${nom}`);
    else if (act === "repeter") { E.brouillon = { sorte: "repeter", objet: id }; placerBulles(); }
    else if (act === "tourner") commencerTour(id);
    else if (act === "sommets") { E.sommets = E.sommets === id ? null : id; rendreSommets(); }
    else if (act === "copier") commencerCopie(id);
    else if (act === "inverser") {
      const d = copie(E.doc), o = objetDoc(id, d);
      if (o) { o.forme.enleve = o.forme.enleve === "droite" ? "gauche" : "droite"; valider(d, "Inverser la coupe"); }
    }
  }, { signal: sig });
  function detacher(id) {
    const o = objetDoc(id);
    if (!o) return;
    if (o.lien && !o.repeter) {
      const d = copie(E.doc), x = objetDoc(id, d);
      delete x.lien;                                  // il garde sa place : pos est déjà celle du lien résolu
      valider(d, "Détacher");
      return;
    }
    // la copie touchée devient une pièce à part : c'est ELLE qui reste choisie (la pièce neuve la plus proche de sa place)
    const r = E.selCopie ? rectDe(groupes(id, E.selCopie)) : null;
    const vise = r ? vue.versModele((r.left + r.right) / 2, (r.top + r.bottom) / 2) : null;
    const avant = new Set((E.doc.objets || []).map((x) => x.id));
    agir({ type: "detacher", objet: id }, "Détacher", () => {
      if (!vise) return;
      let mieux = null;
      for (const x of E.doc.objets || []) {
        const q = avant.has(x.id) ? null : rectDe(groupes(x.id, 0));
        if (!q) continue;
        const m = vue.versModele((q.left + q.right) / 2, (q.top + q.bottom) / 2);
        const ecart = Math.hypot(m[0] - vise[0], m[1] - vise[1]);
        if (!mieux || ecart < mieux.ecart) mieux = { id: x.id, ecart };
      }
      if (mieux) selectionner(mieux.id);
    });
  }

  // ---------------------------------------------------------------- la proposition (« ✓ ×3 autour du centre »)
  function proposer(liste) {
    const s = liste[0];
    if (!s || E.refusees.has(s.cle) || (E.brouillon && E.brouillon.sorte !== "repeter") || !groupes(s.objet, 0).length) { cacherProposition(); return; }
    E.sugg = { s, n: s.n };
    dessinerProposition();
    if (E.etat !== "saisie") entrer("suggestion");
  }
  function dessinerProposition() {
    const { s, n } = E.sugg;
    const pas = s.type === "polaire" ? (s.tour || 360) / n : 0;
    const tfs = s.type === "polaire" ? Array.from({ length: n - 1 }, (_, k) => ({ rotation: pas * (k + 1), centre: s.centre }))
      : [{ miroir: [s.axe && s.axe.point ? s.axe.point[0] : 0] }];
    apercu.fantomes(groupes(s.objet, 0), tfs);
    bulle.dataset.sqType = s.type;
    bulle.dataset.sqN = String(n);
    bulle.innerHTML = s.type === "polaire"
      ? `<button type="button" class="sq-mb sq-mb-prim" data-sq-act="accepter">✓ ×${n} ${esc(s.texte || "autour du centre")}</button>`
        + `<button type="button" class="sq-mb" data-sq-act="moins" aria-label="Une de moins"${n <= 2 ? " disabled" : ""}>−</button>`
        + `<button type="button" class="sq-mb" data-sq-act="plus" aria-label="Une de plus"${n >= 12 ? " disabled" : ""}>+</button>`
        + '<button type="button" class="sq-mb" data-sq-act="refuser" aria-label="Refuser">✕</button>'
      : `<button type="button" class="sq-mb sq-mb-prim" data-sq-act="accepter">✓ ${esc(s.texte || "Symétrique")}</button>`
        + '<button type="button" class="sq-mb" data-sq-act="refuser" aria-label="Refuser">✕</button>';
    bulle.hidden = false;
    placerBulles();
  }
  function cacherProposition() {
    E.sugg = null;
    bulle.hidden = true;
    apercu.vider("fantomes");
    if (E.etat === "suggestion") entrer(E.sel !== null ? "selection" : E.doc.objets.length ? "repos" : "vide");
  }
  function docPropose() {
    const { s, n } = E.sugg, d = copie(E.doc), o = objetDoc(s.objet, d);
    if (!o) return null;
    o.repeter = s.type === "polaire" ? { ...(s.repeter || { type: "polaire", centre: s.centre }), n, pas: (s.tour || 360) / n }
      : (s.repeter || { type: "miroir", axe: s.axe });
    return d;
  }
  function accepterProposition() {
    if (!E.sugg) return;
    const d = docPropose(), lib = E.sugg.s.type === "polaire" ? `×${E.sugg.n} autour du centre` : "Symétrique";
    cacherProposition();
    E.sel = null;
    if (d) valider(d, lib, {}, () => selectionner(null));
  }
  bulle.addEventListener("click", (ev) => {
    const b = ev.target.closest("button[data-sq-act]");
    if (!b || !E.sugg) return;
    const act = b.dataset.sqAct;
    if (act === "accepter") accepterProposition();
    else if (act === "refuser") { E.refusees.add(E.sugg.s.cle); cacherProposition(); if (E.provisoire) afficher(E.ed, false); }
    else if (act === "moins" || act === "plus") { E.sugg.n = Math.min(12, Math.max(2, E.sugg.n + (act === "plus" ? 1 : -1))); dessinerProposition(); }
  }, { signal: sig });
  // au survol (souris) ou à l'appui (doigt) de ✓ : les résultats provisoires AVEC la répétition
  const voirPropose = () => { if (E.sugg) { const d = docPropose(); if (d) previsualiser(d); } };
  const quitterPropose = () => { if (E.provisoire && E.sugg) afficher(E.ed, false); };
  bulle.addEventListener("pointerenter", (ev) => { if (ev.target.closest && ev.pointerType === "mouse") voirPropose(); }, { capture: true, signal: sig });
  bulle.addEventListener("pointerover", (ev) => { if (ev.pointerType === "mouse" && ev.target.closest('[data-sq-act="accepter"]')) voirPropose(); }, { signal: sig });
  bulle.addEventListener("pointerout", (ev) => { if (ev.pointerType === "mouse" && ev.target.closest('[data-sq-act="accepter"]')) quitterPropose(); }, { signal: sig });

  // ---------------------------------------------------------------- « Lequel ? »
  function demanderLequel(objs, x, y, choisir, { toutes = false } = {}) {
    const z = zone.getBoundingClientRect();
    const noms = objs.map((o) => [`${o.objet}:${o.copie}`, (infoObjet(o.objet) || {}).nom || `objet ${o.objet}`]);
    lequel.innerHTML = '<span class="sq-lequel-t">Lequel ?</span>'
      + noms.map(([c, n]) => `<button type="button" class="sq-mb" data-sq-cible="${c}">${esc(n)}</button>`).join("")
      + (toutes ? '<button type="button" class="sq-mb" data-sq-cible="toutes">Toutes</button>' : "");
    lequel.hidden = false;
    E.lequel = choisir;
    const w = lequel.offsetWidth, h = lequel.offsetHeight;
    const px = Math.min(Math.max(x - z.left - w / 2, 6), z.width - w - 6);
    let py = y - z.top - h - 48;                       // au-dessus du doigt, hors des deux objets
    if (py < 6) py = Math.min(y - z.top + 48, z.height - h - 6);
    lequel.style.transform = `translate(${Math.round(px)}px, ${Math.round(py)}px)`;
  }
  function cacherLequel() { lequel.hidden = true; E.lequel = null; }
  lequel.addEventListener("click", (ev) => {
    const b = ev.target.closest("button[data-sq-cible]");
    if (!b || !E.lequel) return;
    const f = E.lequel;
    cacherLequel();
    f(b.dataset.sqCible);
  }, { signal: sig });

  // ================================================================ la saisie d'une cote
  // c : la cote (du moteur) ou une saisie libre { cle, titre, unite, saisie } ; mode « pave » (doigt) ou « champ »
  function ouvrirSaisie(cle, type, { initial = null, libre = null, surValider = null } = {}) {
    const c = libre || cote(cle);
    if (!c) return;
    if (E.saisie) fermerSaisie(false);
    fermerCommande();
    const mode = type === "mouse" || type === "clavier" ? "champ" : "pave";
    E.saisie = { cle: c.cle, c, mode, surValider, avant: String(c.saisie ?? ""), entiere: vue.estEntiere() };
    inviter("");
    if (!libre) E.active = c.cle;
    coque.dataset.sqSaisie = mode;
    entrer("saisie");
    feuille.dataset.sqCle = c.cle;
    feuille.dataset.sqMode = mode;
    feuille.innerHTML = `<div class="sq-s-tete"><span class="sq-s-titre">${esc(c.titre || "Cote")}</span>`
      + `<input class="sq-s-champ" data-sq-champ inputmode="decimal" autocomplete="off" aria-label="${esc(c.titre || "Valeur")}">`
      + `<span class="sq-s-unite">${esc(c.unite || "")}</span><span class="sq-s-borne" hidden></span>`
      + (mode === "champ" ? '<button type="button" class="sq-mb" data-sq-act="ok">OK</button>' : "") + "</div>"
      // les puces de la cote (arc | corde, ext | moy | int, radiaux | parallèles) : UNE rangée qui défile de côté, le dessin
      // garde sa hauteur
      + ((c.choix || []).length ? '<div class="sq-s-choix">' + c.choix.map((g) => `<span class="sq-s-groupe" role="group" aria-label="${esc(g.groupe)}">` + g.options.map((o) =>
        `<button type="button" class="sq-puce" data-sq-choix="${esc(o.valeur)}" data-sq-groupe="${esc(g.groupe)}" aria-pressed="${o.valeur === g.actif}">${esc(o.texte)}</button>`).join("") + "</span>").join("") + "</div>" : "")
      + (mode === "pave" ? '<div class="sq-s-pave"></div>' : "");
    feuille.hidden = false;
    const champ = feuille.querySelector("[data-sq-champ]");
    champ.value = initial !== null ? initial : String(c.saisie ?? "");
    if (mode === "pave") {
      E.pave = monterPave(feuille.querySelector(".sq-s-pave"), {
        champ: () => champ,
        surValider: () => validerSaisie(false),
        surSuivant: () => validerSaisie(true),
        surAnnuler: () => fermerSaisie(true),
        suivant: () => !!(E.saisie && E.saisie.c.suivante),
      });
    } else {
      // le champ se pose SUR la pastille de la cote (sinon en haut du dessin)
      const p = zone.querySelector(`[data-sq-cote="${CSS.escape(c.cle)}"]`);
      const z = zone.getBoundingClientRect();
      const r = p && !p.hidden ? p.getBoundingClientRect() : null;
      const x = r ? r.left + r.width / 2 - z.left : z.width / 2, y = r ? r.top + r.height / 2 - z.top : 40;
      feuille.style.left = `${Math.round(Math.min(Math.max(x, 130), z.width - 130))}px`;
      feuille.style.top = `${Math.round(Math.min(Math.max(y, 24), z.height - 24))}px`;
      champ.focus({ preventScroll: true });
    }
    champ.select();
    champ.addEventListener("input", apercuSaisie, { signal: sig });
    champ.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter") { ev.preventDefault(); validerSaisie(false); }
      else if (ev.key === "Escape") { ev.preventDefault(); ev.stopPropagation(); fermerSaisie(true); }
      else if (ev.key === "Tab" && E.saisie && E.saisie.mode === "champ") { ev.preventDefault(); validerSaisie(true); }
    }, { signal: sig });
    pastilles();
    if (c.ancre) requestAnimationFrame(() => requestAnimationFrame(() => { if (E.saisie && E.saisie.c === c) vue.garderVisible(c.ancre[0], c.ancre[1]); }));
    apercuSaisie();
  }
  function ouvrirSaisieLibre(c, surValider) { ouvrirSaisie(c.cle, E.type, { libre: c, surValider }); }
  // la géométrie suit chaque touche quand le moteur l'a nommé (un déplacement par unité de la cote : c.apercu) ; les
  // bornes du moteur refusent la valeur dans le pavé même
  function apercuSaisie() {
    const s = E.saisie;
    if (!s) return;
    const champ = feuille.querySelector("[data-sq-champ]");
    const v = lireNombre(champ.value);
    const c = s.c;
    const horsBornes = v !== null && ((c.min !== null && c.min !== undefined && v <= c.min) || (c.max !== null && c.max !== undefined && v >= c.max)
      || (c.refus !== null && c.refus !== undefined && v === c.refus));
    const borne = feuille.querySelector(".sq-s-borne");
    borne.hidden = !horsBornes;
    borne.textContent = horsBornes ? (c.borne || "hors domaine") : "";
    feuille.toggleAttribute("data-sq-refus", horsBornes);
    const ok = E.pave ? E.pave.element.querySelector('[data-touche="ok"]') : feuille.querySelector('[data-sq-act="ok"]');
    if (ok) ok.disabled = horsBornes;
    const sui = E.pave ? E.pave.element.querySelector('[data-touche="suivant"]') : null;
    if (sui) sui.disabled = horsBornes;
    if (c.apercu && c.apercu.deplacer && v !== null && !horsBornes && typeof c.valeur === "number") {
      const dv = v - c.valeur;
      for (const m of c.apercu.deplacer) apercu.transformer(groupes(m.objet, m.copie ?? 0), { translation: [m.vecteur[0] * dv, m.vecteur[1] * dv] });
    }
  }
  function remettreApercuSaisie(s) {
    if (s && s.c.apercu && s.c.apercu.deplacer) for (const m of s.c.apercu.deplacer) apercu.remettre(groupes(m.objet, m.copie ?? 0));
  }
  function validerSaisie(suivante) {
    const s = E.saisie;
    if (!s) return;
    const champ = feuille.querySelector("[data-sq-champ]");
    const texte = finir(champ.value);
    if (feuille.hasAttribute("data-sq-refus")) { toast(s.c.borne || "Valeur hors domaine", true); return; }
    const suite = suivante ? s.c.suivante : null;
    fermerSaisie(false);
    if (s.surValider) { if (texte !== "") s.surValider(texte); return; }
    const b = E.brouillon;
    if (texte !== "" && (texte !== s.avant || (b && b.id === s.c.objet))) {
      if (b && b.id === s.c.objet && b.sorte === "coupe") {
        // une cote de la coupe en aperçu : le brouillon change, la coupe n'est pas encore validée
        previsualiser(b.doc, { agir: { type: "cote", cle: s.cle, valeur: texte } }, (ed) => { b.doc = ed.document; redessinerCoupe(); });
      } else if (b && b.id === s.c.objet) {
        const doc = b.doc;
        E.brouillon = null;
        apercu.vider();
        envoyer(() => ({ d: encoder(doc), agir: { type: "cote", cle: s.cle, valeur: texte } }), { libelle: b.libelle || s.c.titre, apres: () => apresPose(b) });
      } else agir({ type: "cote", cle: s.cle, valeur: texte }, `${s.c.titre} ${texte}`);
    } else if (b && b.id === s.c.objet && b.sorte !== "coupe") abandonnerBrouillon(true);
    if (suite) requestAnimationFrame(() => ouvrirSaisie(suite, s.mode === "champ" ? "mouse" : "touch"));
  }
  function fermerSaisie(annule) {
    const s = E.saisie;
    if (!s) return;
    remettreApercuSaisie(s);
    E.saisie = null;
    if (E.pave) { E.pave.fermer(); E.pave = null; }
    feuille.hidden = true;
    // la vue était entière avant la saisie (le recadrage au-dessus du pavé l'a déplacée) : elle le redevient — sauf si
    // une pose vient de l'élargir exprès pour montrer où poser (E.refaireVue)
    if (s.entiere) requestAnimationFrame(() => { if (!E.saisie && !E.refaireVue) { vue.vueEntiere(); etatBarre(); } });
    // (au clavier, le dessin reprend le focus : Tab, les chiffres et les lettres y reviennent)
    if (s.mode === "champ" && feuille.contains(document.activeElement)) svg.focus({ preventScroll: true });
    feuille.innerHTML = "";
    delete feuille.dataset.sqCle;
    delete coque.dataset.sqSaisie;
    entrer(E.brouillon ? (E.brouillon.sorte === "coupe" ? "apercu" : "outil") : E.outil !== "aucun" ? "outil" : E.sel !== null ? "selection" : E.doc.objets.length ? "repos" : "vide");
    if (annule && E.brouillon && E.brouillon.id === s.c.objet && E.brouillon.sorte !== "coupe") abandonnerBrouillon(true);
    if (annule && s.c.cle && s.c.cle.startsWith("forme:")) abandonnerForme();
    pastilles();
    placerBulles();
  }
  feuille.addEventListener("click", (ev) => {
    const ok = ev.target.closest('[data-sq-act="ok"]');
    if (ok) { validerSaisie(false); return; }
    const p = ev.target.closest("button[data-sq-choix]");
    if (!p || !E.saisie) return;
    const s = E.saisie;
    for (const x of feuille.querySelectorAll(`[data-sq-groupe="${CSS.escape(p.dataset.sqGroupe)}"]`)) x.setAttribute("aria-pressed", x === p ? "true" : "false");
    // une puce recalcule tout de suite ; la saisie reste ouverte sur la même cote
    agir({ type: "choix", cle: s.cle, groupe: p.dataset.sqGroupe, valeur: p.dataset.sqChoix }, `${s.c.titre} · ${p.textContent}`, (ed) => {
      const n = (ed.cotes || []).find((c) => c.cle === s.cle);
      if (n && E.saisie && E.saisie.cle === s.cle) { E.saisie.c = n; pastilles(); }
    });
  }, { signal: sig });

  // ================================================================ Ajouter : la forme, ses cotes, la pose
  const famillesEl = formes.querySelector("[data-sq-familles]");
  function montrerFamilles(oui, famille = E.dernieres.famille) {
    if (famillesEl) famillesEl.hidden = !oui;
    for (const t of formes.querySelectorAll("[data-sq-tailles]")) t.hidden = !oui || t.dataset.sqTailles !== famille;
    for (const b of formes.querySelectorAll("[data-sq-famille]")) b.setAttribute("aria-pressed", b.dataset.sqFamille === famille ? "true" : "false");
    formes.toggleAttribute("data-sq-profil", oui);
    if (oui) E.dernieres.famille = famille;
  }
  formes.addEventListener("click", (ev) => {
    const f = ev.target.closest("[data-sq-forme]"), fam = ev.target.closest("[data-sq-famille]"), pr = ev.target.closest("[data-sq-profil]");
    const type = ev.detail === 0 ? "clavier" : E.type;
    if (ev.target.closest('[data-sq-act="exemples"]')) { ouvrirMenu(true); return; }
    if (fam) { montrerFamilles(true, fam.dataset.sqFamille); if (E.saisie) { E.saisie.c.titre = `${fam.dataset.sqFamille} · taille`; const t = feuille.querySelector(".sq-s-titre"); if (t) t.textContent = E.saisie.c.titre; } return; }
    if (pr) { if (E.saisie) fermerSaisie(false); nouvellePiece({ type: "profil", famille: E.dernieres.famille, nom: pr.dataset.sqProfil }, libelleProfil(pr)); return; }
    if (!f) return;
    const k = f.dataset.sqForme;
    if (k === "profil") {
      montrerFamilles(true);
      ouvrirSaisieLibre({ cle: "forme:profil", titre: `${E.dernieres.famille} · taille`, unite: "", saisie: "" }, (t) => choisirProfil(t));
      return;
    }
    montrerFamilles(false);
    if (k === "contour") { commencerContour(); return; }
    const chaines = { tube: [["d", "Tube · Ø"], ["t", "Tube · t"]], plat: [["b", "Plat · b"], ["h", "Plat · h"]], rond: [["d", "Rond · Ø"]] }[k];
    saisirForme(k, chaines, 0, {}, type);
  }, { signal: sig });
  // les cotes d'une forme neuve, l'une après l'autre (« Suivant › ») ; « OK » garde les dernières valeurs des suivantes
  // (le second tube : « 40 », OK — t = 3 est gardé)
  // (refus : la valeur que le moteur vient de refuser pour cette forme et sa raison — « épaisseur impossible : t = 60 mm
  //  ≥ d/2 = 50 mm » — la même valeur est refusée dans le pavé même, sans recopier la règle ici : R3)
  function saisirForme(k, chaine, i, valeurs, type, refus = null) {
    const [cle, titre] = chaine[i];
    const der = E.dernieres[k] || {};
    const libre = { cle: `forme:${cle}`, titre, unite: "mm", saisie: der[cle] || "", suivante: i + 1 < chaine.length ? `forme:${chaine[i + 1][0]}` : null };
    if (refus) { libre.refus = refus.valeur; libre.borne = refus.message; }
    ouvrirSaisie(libre.cle, type, { libre, surValider: null });
    E.saisie.surValider = (texte) => {
      valeurs[cle] = texte;
      E.dernieres[k] = { ...E.dernieres[k], [cle]: texte };
      const reste = chaine.slice(i + 1);
      const manque = reste.find(([c]) => !(E.dernieres[k] || {})[c]);
      if (E.saisieSuivante && i + 1 < chaine.length) { E.saisieSuivante = false; saisirForme(k, chaine, i + 1, valeurs, type); return; }
      if (manque) { saisirForme(k, chaine, chaine.indexOf(manque), valeurs, type); return; }
      const forme = { type: k };
      for (const [c] of chaine) forme[c] = lireNombre(valeurs[c] ?? E.dernieres[k][c]);
      if (Object.values(forme).some((v) => v === null)) return;
      // une forme que le moteur refuse (t ≥ d/2) n'entre pas dans la section : la saisie se rouvre sur sa dernière cote
      const der_ = chaine[chaine.length - 1][0];
      nouvellePiece(forme, `${{ tube: "Tube", plat: "Plat", rond: "Rond" }[k]}`,
        (message) => saisirForme(k, chaine, chaine.length - 1, valeurs, type, { valeur: forme[der_], message }));
    };
  }
  // la réponse signale la forme de la pièce neuve comme impossible : elle sort de l'historique (le document d'avant est
  // rendu) et sa saisie se rouvre avec la raison du moteur ; rend vrai dans ce cas
  function refuserForme(ed, id, reprendre) {
    const s = reprendre && ed && (ed.signalements || []).find((x) => x.code === "forme_invalide" && x.objet === id);
    if (!s) return false;
    E.pile.pop();
    E.ip = E.pile.length - 1;
    const d = E.ip >= 0 ? E.pile[E.ip].d : "";
    envoyer(() => ({ d }), { sorte: "pile", apres: () => { etatBarre(); reprendre(s.message); } });
    return true;
  }
  function choisirProfil(texte) {
    const fam = E.dernieres.famille;
    const liste = [...formes.querySelectorAll(`[data-sq-tailles="${CSS.escape(fam)}"] [data-sq-profil]`)];
    // (lot DH, étape 4, P11, K4.7) le bouton écrit la taille à la française (« 114,3×6,3 ») : une taille tapée au clavier
    // (« 114.3x6.3 », « 114,3x6,3 ») s'y retrouve — « × » et « x », la virgule et le point entre deux chiffres se valent
    const taille = (t) => String(t).trim().toLowerCase().replace(/×/g, "x").replace(/(\d),(?=\d)/g, "$1.");
    const exact = liste.find((b) => taille(b.textContent) === taille(texte));
    if (exact) { nouvellePiece({ type: "profil", famille: fam, nom: exact.dataset.sqProfil }, libelleProfil(exact)); return; }
    // un nom inconnu est refusé : la taille la plus proche est proposée (montrée dans la liste)
    const v = lireNombre(texte);
    let mieux = null;
    for (const b of liste) { const x = lireNombre(b.textContent); if (x !== null && v !== null && (!mieux || Math.abs(x - v) < Math.abs(lireNombre(mieux.textContent) - v))) mieux = b; }
    toast(mieux ? `« ${fam} ${texte} » n'existe pas : ${libelleProfil(mieux)} ?` : `« ${fam} ${texte} » n'existe pas`, true);
    if (mieux) { mieux.focus({ preventScroll: true }); mieux.scrollIntoView({ block: "nearest", inline: "center" }); }
  }
  function abandonnerForme() { montrerFamilles(false); if (E.outil === "ajouter" && E.doc.objets.length) armer("aucun"); }
  // la pièce neuve : à l'origine dans une section vide ; sinon elle suit le doigt jusqu'au toucher qui la pose
  function nouvellePiece(forme, libelle, reprendre = null) {
    montrerFamilles(false);
    if (forme.type === "profil") E.dernieres.famille = forme.famille;
    const id = nouvelId();
    const o = { id, role: "plein", forme, pos: [0, 0] };
    if (!E.doc.objets.length) {
      const d = copie(E.doc);
      d.objets.push(o);
      armer("aucun");
      valider(d, libelle, {}, (ed) => { if (refuserForme(ed, id, reprendre)) return; E.vueFaite = false; vue.vueEntiere(); selectionner(id); });
      return;
    }
    // la pose : le moteur dessine la pièce une fois (aperçu), son groupe suit ensuite le pointeur (transformation) ; la vue
    // entière s'élargit le temps de la pose (de la place autour de la section), et se refait sur la section complétée
    const fe = vue.fenetre();
    const p0 = [Math.round(fe.x + fe.w / 2), Math.round(-(fe.y + fe.h / 2))];
    if (vue.estEntiere()) { vue.elargir(ELARGIR_POSE); E.refaireVue = true; }
    o.pos = p0;
    const d = copie(E.doc);
    d.objets.push(o);
    E.outil = "ajouter";
    coque.dataset.sqOutil = "ajouter";
    formes.hidden = true;
    E.brouillon = { sorte: "pose", id, objet: o, p0, doc: d, libelle, sources: null, reprendre };
    entrer("outil");
    inviter("Touchez pour poser");
    previsualiser(d, {}, (ed) => {
      if (!(E.brouillon && E.brouillon.id === id)) return;
      const mauvais = reprendre && (ed.signalements || []).find((x) => x.code === "forme_invalide" && x.objet === id);
      if (mauvais) { abandonnerBrouillon(true); reprendre(mauvais.message); return; }
      E.brouillon.sources = groupes(id);
    });
  }
  // (une accroche qui nomme l'objet lui-même — son centre, une médiatrice tirée de lui — ne l'accroche pas)
  const deLui = (id) => (a) => a.objet === id || (a.a && a.a[0] === id) || (a.b && a.b[0] === id);
  function suivrePose(info) {
    const b = E.brouillon;
    E.dernierGlisser = () => { if (E.brouillon === b) suivrePose(info); };
    const r = accrocher(info, deLui(b.id));
    b.point = r.point;
    b.accroche = r.accroche;
    b.r = r;
    const t = { translation: [r.point[0] - b.p0[0], r.point[1] - b.p0[1]] };
    if (b.sorte === "copie") apercu.poser(b.sources, t);
    else if (b.sources) apercu.transformer(b.sources, t);
    apercu.accroche(r.accroche, { alignements: r.alignements });
    inviter(`${r.accroche.nom ? r.accroche.nom + " · " : ""}y = ${fr(r.point[0])} ; z = ${fr(r.point[1])}`, 0);
  }
  // la pose d'un objet sur un point accroché ; posé sur la médiatrice de deux centres, il naît avec ce LIEN (sa hauteur :
  // le point projeté sur la droite nommée) — rend la cote à ouvrir ensuite
  function poserSur(o, p, a) {
    o.pos = [p[0], p[1]];
    delete o.lien;
    if (!(a && a.type === "mediatrice" && a.a && a.b)) return null;
    const n = a.direction, h = (p[0] - a.droite.point[0]) * n[0] + (p[1] - a.droite.point[1]) * n[1];
    o.lien = { type: "mediatrice", a: a.a, b: a.b, hauteur: Math.round(h * 1000) / 1000, decalage: 0 };
    return `${o.id}:hauteur`;
  }
  function deposer(info) {
    const b = E.brouillon;
    if (info) suivrePose(info);
    const d = copie(E.doc);
    const o = copie(b.objet);
    const ouvrir = poserSur(o, b.point || b.p0, b.accroche);
    d.objets.push(o);
    E.brouillon = null;
    E.dernierGlisser = null;
    apercu.vider();
    inviter("");
    armer("aucun");
    const type = info ? info.type : E.type;
    valider(d, b.libelle, {}, (ed) => {
      if (refuserForme(ed, o.id, b.reprendre)) return;
      if (E.refaireVue) { E.refaireVue = false; vue.vueEntiere(); etatBarre(); }
      selectionner(o.id);
      if (ouvrir) ouvrirSaisie(ouvrir, type);
      else proposerAutre(b.r, (c) => { const d2 = copie(E.doc), x = objetDoc(o.id, d2); if (!x) return; const ouv = poserSur(x, c.point, c); valider(d2, "Autre accroche", {}, () => { selectionner(o.id); if (ouv) ouvrirSaisie(ouv, type); }); });
    });
  }
  function apresPose(b) { if (b && b.id) { armer("aucun"); selectionner(b.id); } }
  function commencerCopie(id) {
    const o = objetDoc(id);
    if (!o) return;
    const c = copie(o);
    c.id = nouvelId();
    delete c.repeter;
    delete c.lien;
    E.brouillon = { sorte: "copie", id: c.id, objet: c, p0: c.pos || [0, 0], libelle: "Copier", sources: groupes(id, 0) };
    E.sel = null;
    marquerSelection();
    E.outil = "ajouter";
    coque.dataset.sqOutil = "ajouter";
    entrer("outil");
    inviter("Touchez pour poser la copie");
    placerBulles();
  }

  // ================================================================ l'accroche du pointeur
  // l'accroche du pointeur ; quand plusieurs sont à portée, son nom dit « · 1/2 » et E.choix (Tab, ou la puce ⇄ après le
  // dépôt) passe à la suivante
  function accrocher(info, exclure = null) {
    const tol = (info.type === "mouse" ? TOLERANCE_SOURIS : TOLERANCE_DOIGT) / vue.pxParMm();
    // (la grille d'accroche : la moitié du pas de la grille dessinée, 1 mm au moins)
    const r = accrocherPoint(info.modele, E.aff && E.aff.accroches, { tolMm: tol, pas: Math.max(1, vue.pasGrille() / 2), sans: info.maj, exclure });
    const n = r.candidats.length;
    if (n < 2) return r;
    const k = (E.choix || 0) % n, c = r.candidats[k];
    return { ...r, point: c.point, accroche: { ...c, nom: `${c.nom} · ${k + 1}/${n}` }, rang: k };
  }
  // la puce « ⇄ <autre accroche> », 3 s après un dépôt : un toucher refait le dépôt sur l'accroche suivante
  let minuterieAutre = 0;
  function proposerAutre(r, refaire) {
    let puce = zone.querySelector('[data-sq-act="autre_accroche"]');
    if (!r || !r.candidats || r.candidats.length < 2) { if (puce) puce.hidden = true; return; }
    const c = r.candidats[((r.rang || 0) + 1) % r.candidats.length];
    if (!puce) {
      puce = document.createElement("button");
      puce.type = "button";
      puce.className = "sq-mb sq-autre sq-ui";
      puce.dataset.sqAct = "autre_accroche";
      zone.append(puce);
      puce.addEventListener("click", () => { const f = puce.sqRefaire; puce.hidden = true; if (f) f(); }, { signal: sig });
    }
    puce.textContent = `⇄ ${c.nom}`;
    puce.sqRefaire = () => refaire(c);
    const [x, y] = vue.versEcran(c.point[0], c.point[1]), { W, H } = vue.taille();
    puce.hidden = false;
    puce.style.transform = `translate(${Math.round(Math.min(Math.max(x - puce.offsetWidth / 2, 6), W - puce.offsetWidth - 6))}px, ${Math.round(Math.min(y + 26, H - puce.offsetHeight - 6))}px)`;
    clearTimeout(minuterieAutre);
    minuterieAutre = setTimeout(() => { puce.hidden = true; }, 3000);
  }

  // ================================================================ Couper
  function finTrait(p1, p2) {
    if (Math.hypot(p2[0] - p1[0], p2[1] - p1[1]) < 1e-6) { apercu.vider("trait"); return; }
    const cibles = piecesTraversees(p1, p2);
    if (!cibles.length) { apercu.vider("trait"); inviter("Le trait ne traverse aucune pièce"); return; }
    const suite = (ids) => {
      const id = nouvelId();
      const angle = Math.round(Math.atan2(p2[1] - p1[1], p2[0] - p1[0]) * 180 / Math.PI * 1e6) / 1e6;
      const o = { id, role: "coupe", forme: { type: "demi_plan", point: [p1[0], p1[1]], angle, enleve: "gauche" }, cibles: ids };
      const d = copie(E.doc);
      d.objets.push(o);
      E.brouillon = { sorte: "coupe", id, doc: d, matiere: (scene.querySelector("path[data-sq-matiere]") || {}).getAttribute?.("d") || "",
        cibles: ids.map((i) => groupes(i).map((g) => (g.querySelector("path") || {}).getAttribute?.("d")).filter(Boolean)).flat() };
      entrer("apercu");
      redessinerCoupe();
      inviter("Touchez le côté à enlever");
      previsualiser(d, {}, (ed) => {
        if (!E.brouillon || E.brouillon.id !== id) return;
        E.brouillon.doc = ed.document;
        const ref = (ed.cotes || []).find((c) => c.objet === id && c.repos && c.sorte === "coupe");
        E.active = ref ? ref.cle : null;
        redessinerCoupe();
        pastilles();
      });
    };
    if (cibles.length > 1) {
      const c = zone.getBoundingClientRect();
      const [x, y] = vue.versEcran((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2);
      demanderLequel(cibles.map((i) => ({ objet: i, copie: 0 })), c.left + x, c.top + y, (ch) => suite(ch === "toutes" ? cibles : [+ch.split(":")[0]]), { toutes: true });
    } else suite(cibles);
  }
  // les pièces que le trait (prolongé dans la vue) traverse : des points le long du trait, sous lesquels on cherche
  function piecesTraversees(p1, p2) {
    const z = zone.getBoundingClientRect();
    const a = vue.versEcran(...p1), b = vue.versEcran(...p2);
    const dx = b[0] - a[0], dy = b[1] - a[1], L = Math.hypot(dx, dy) || 1;
    const ids = new Set();
    const n = Math.ceil(Math.hypot(z.width, z.height) / 4);
    for (let i = -n; i <= n; i++) {
      const x = a[0] + dx / L * i * 4, y = a[1] + dy / L * i * 4;
      if (x < 0 || y < 0 || x > z.width || y > z.height) continue;
      for (const el of document.elementsFromPoint(z.left + x, z.top + y)) {
        const g = el.closest && el.closest('g[data-sq-objet][data-sq-role="plein"]');
        if (g && zone.contains(g)) ids.add(+g.dataset.sqObjet);
      }
    }
    return [...ids];
  }
  function redessinerCoupe() {
    const b = E.brouillon;
    if (!b || b.sorte !== "coupe") return;
    const o = objetDoc(b.id, b.doc);
    const f = o.forme, a = f.angle * Math.PI / 180;
    const q = [f.point[0] + Math.cos(a), f.point[1] + Math.sin(a)];
    apercu.trait(f.point, q, { valide: true });
    apercu.chute(f.point, f.angle, f.enleve, b.cibles, b.matiere);
    placerBulles();
  }
  function choisirCote(point) {
    const b = E.brouillon, o = objetDoc(b.id, b.doc), f = o.forme, a = f.angle * Math.PI / 180;
    const croix = Math.cos(a) * (point[1] - f.point[1]) - Math.sin(a) * (point[0] - f.point[0]);
    const cote = croix > 0 ? "gauche" : "droite";
    if (cote === f.enleve) return;
    f.enleve = cote;
    redessinerCoupe();
    previsualiser(b.doc, {}, (ed) => { if (E.brouillon === b) { b.doc = ed.document; redessinerCoupe(); } });
  }
  function inverserCoupe() {
    const b = E.brouillon, o = objetDoc(b.id, b.doc);
    o.forme.enleve = o.forme.enleve === "gauche" ? "droite" : "gauche";
    redessinerCoupe();
    previsualiser(b.doc, {}, (ed) => { if (E.brouillon === b) { b.doc = ed.document; redessinerCoupe(); } });
  }
  function validerCoupe() {
    const b = E.brouillon;
    if (!b) return;
    E.brouillon = null;
    apercu.vider();
    inviter("");
    armer("aucun");
    valider(b.doc, "Couper", {}, () => selectionner(b.id));
  }

  // ================================================================ Enlever : une entaille sur la paroi d'un tube, un trou
  // la paroi d'un tube sous le pointeur : la distance au centre du tube (le pointeur projeté en polaire) entre ses deux
  // rayons ; l'angle s'accroche aux quadrants et aux angles ronds de 15° ; le point, sur le cercle extérieur
  function surParoi(info) {
    const sous = objetsSous(zone, info.x, info.y, info.type === "mouse" ? 4 : PROCHES_PX);
    for (const s of sous) {
      const o = objetDoc(s.objet);
      if (!o || o.role !== "plein" || o.forme.type !== "tube") continue;
      const c = ((E.aff.accroches || {}).points || []).find((a) => a.type === "centre" && a.objet === o.id && a.copie === s.copie);
      if (!c) continue;
      const dy = info.modele[0] - c.point[0], dz = info.modele[1] - c.point[1];
      const tol = (info.type === "mouse" ? TOLERANCE_SOURIS : TOLERANCE_DOIGT) / vue.pxParMm();
      const rho = Math.hypot(dy, dz), R = o.forme.d / 2, ri = R - o.forme.t;
      if (rho < ri - tol || rho > R + tol) continue;
      const angle = (accrocherAngle(Math.atan2(dz, dy) * 180 / Math.PI, ANGLES_RONDS) + 360) % 360;
      const a = angle * Math.PI / 180;
      return { tube: o, angle, point: [c.point[0] + R * Math.cos(a), c.point[1] + R * Math.sin(a)] };
    }
    return null;
  }
  function enlever(info) {
    const r = accrocher(info);
    const sous = objetsSous(zone, info.x, info.y, info.type === "mouse" ? 4 : PROCHES_PX);
    const pe = surParoi(info);
    if (pe) {
      const o = pe.tube;
      return creerOutil({ type: "entaille", hote: o.id, angle: pe.angle, largeur: lireNombre(E.dernieres.entaille) || Math.max(10, Math.round(o.forme.d / 80) * 10),
        mesure: "arc", rayon: "ext", flancs: "radiaux" }, [o.id], [0, 0], "largeur", "Entaille", info.type);
    }
    const plein = sous.find((s) => s.role === "plein");
    if (!plein) { inviter("Touchez la paroi ou la pièce"); return; }
    creerOutil({ type: "rond", d: 20 }, [plein.objet], r.point, "d", "Trou", info.type);
  }
  function creerOutil(forme, cibles, pos, cleSaisie, libelle, type) {
    const id = nouvelId();
    const o = { id, role: "trou", forme, cibles, pos };
    const d = copie(E.doc);
    d.objets.push(o);
    E.brouillon = { sorte: "outil", id, doc: d, libelle };
    // la saisie s'ouvre tout de suite sur la cote principale ; la cote du moteur arrive avec l'aperçu
    const libre = { cle: `${id}:${cleSaisie}`, objet: id, titre: libelle === "Entaille" ? "Entaille · largeur" : "Trou · Ø", unite: "mm", saisie: String(forme[cleSaisie === "largeur" ? "largeur" : "d"]) };
    ouvrirSaisie(libre.cle, type, { libre });
    E.saisie.surValider = null;
    previsualiser(d, {}, (ed) => {
      const c = (ed.cotes || []).find((x) => x.cle === libre.cle);
      if (c && E.saisie && E.saisie.cle === libre.cle) { E.saisie.c = { ...c, objet: id }; pastilles(); vue.garderVisible(c.ancre[0], c.ancre[1]); }
    });
  }
  function trouRectangle(p, q) {
    const sous = objetsSous(zone, ...vue.versClient((p[0] + q[0]) / 2, (p[1] + q[1]) / 2), 2).filter((s) => s.role === "plein");
    const b = Math.abs(q[0] - p[0]), h = Math.abs(q[1] - p[1]);
    if (b < 1e-6 || h < 1e-6) return;
    const d = copie(E.doc), id = nouvelId();
    d.objets.push({ id, role: "trou", forme: { type: "rect", b, h }, pos: [(p[0] + q[0]) / 2, (p[1] + q[1]) / 2], ...(sous.length ? { cibles: [...new Set(sous.map((s) => s.objet))] } : {}) });
    armer("aucun");
    valider(d, "Trou", {}, () => selectionner(id));
  }

  // ================================================================ Tourner, contour
  function commencerTour(id) {
    const c = ((E.aff.accroches || {}).points || []).find((a) => a.type === "centre" && a.objet === id && a.copie === 0);
    const o = objetDoc(id);
    const pivot = c ? c.point : (o && o.pos) || [0, 0];
    E.brouillon = { sorte: "tourner", objet: id, pivot: pivot.slice(), angle: 90 };
    dessinerTour();
  }
  function dessinerTour() {
    const b = E.brouillon;
    const r = 70 / vue.pxParMm();
    const a = b.angle * Math.PI / 180;
    apercu.pivot(b.pivot, [b.pivot[0] + r * Math.cos(a), b.pivot[1] + r * Math.sin(a)]);
    apercu.transformer(groupes(b.objet), { rotation: b.angle, centre: b.pivot });
    inviter(`Tourner ${fr(b.angle, 0)}° autour du pivot`, 0);
    placerBulles();
  }
  function commencerContour() {
    armer("ajouter");
    formes.hidden = true;
    E.brouillon = { sorte: "contour", points: [] };
    inviter("Touchez les sommets ; le premier ferme", 0);
  }
  function fermerContour() {
    const b = E.brouillon;
    if (!b || b.points.length < 3) { inviter("Trois sommets au moins"); return; }
    const d = copie(E.doc), id = nouvelId();
    d.objets.push({ id, role: "plein", forme: { type: "contour", sommets: b.points, bulges: b.points.map(() => 0) }, pos: [0, 0] });
    E.brouillon = null;
    apercu.vider();
    inviter("");
    armer("aucun");
    valider(d, "Contour", {}, () => selectionner(id));
  }

  function abandonnerBrouillon(rendre = false) {
    const b = E.brouillon;
    if (!b) return;
    E.brouillon = null;
    if (b.sorte === "tourner") apercu.remettre(groupes(b.objet));
    if (b.sources) apercu.remettre(b.sources);
    apercu.vider();
    inviter("");
    if (rendre && E.ed && (E.provisoire || b.sorte === "outil" || b.sorte === "pose")) afficher(E.ed, false);
    if (E.saisie && E.saisie.c.objet === b.id) fermerSaisie(false);
    if (rendre && E.outil !== "aucun") armer("aucun");
    else { entrer(E.sel !== null ? "selection" : E.doc.objets.length ? "repos" : "vide"); placerBulles(); }
  }

  // ================================================================ les gestes sur le dessin
  const gestes = cablerGestes({
    zone, racine: coque, vue, signal: sig,
    rappels: {
      toucher, survol,
      debut(info, ev) {
        E.type = info.type;
        E.choix = 0;
        cacherLequel();
        const b = E.brouillon;
        const d0 = { ...info, x: info.depart.x, y: info.depart.y, modele: info.depart.modele };
        // une pièce en pose, une copie : elle suit le glisser, le relâcher la pose
        if (b && (b.sorte === "pose" || b.sorte === "copie")) return { glisser: suivrePose, fin: (i) => deposer(i), annuler: () => {} };
        if (b && b.sorte === "tourner") {
          const cible = info.cible && info.cible.closest && info.cible.closest("[data-sq-pivot], [data-sq-poignee]");
          if (!cible) return null;
          const pivotBouge = cible.hasAttribute("data-sq-pivot");
          return {
            glisser: (i) => {
              if (pivotBouge) { b.pivot = accrocher(i, deLui(b.objet)).point; }
              else b.angle = accrocherAngle(Math.atan2(i.modele[1] - b.pivot[1], i.modele[0] - b.pivot[0]) * 180 / Math.PI, ANGLES_RONDS);
              dessinerTour();
            },
            fin: () => dessinerTour(), annuler: () => dessinerTour(),
          };
        }
        // tirer un fantôme : le nombre de copies suit l'angle (×3 → ×4)
        const fant = info.cible && info.cible.closest && info.cible.closest("[data-sq-fantome]");
        if (fant && E.sugg && E.sugg.s.type === "polaire") {
          const s = E.sugg.s, k = +fant.dataset.sqFantome;
          const o = objetDoc(s.objet);
          const a0 = o && o.forme.type === "entaille" ? o.forme.angle : 90;
          return {
            glisser: (i) => {
              const a = Math.atan2(i.modele[1] - s.centre[1], i.modele[0] - s.centre[0]) * 180 / Math.PI;
              let pas = (((a - a0) % 360) + 360) % 360 / k;
              if (pas > 180) pas = 360 - pas;
              const n = Math.min(12, Math.max(2, Math.round(360 / Math.max(pas, 1))));
              if (n !== E.sugg.n) { E.sugg.n = n; dessinerProposition(); }
            },
            fin: () => {}, annuler: () => {},
          };
        }
        if (E.outil === "couper" && !b) {
          const p1 = accrocher(d0).point;
          E.trait = { p1, p2: p1 };
          return {
            glisser: (i) => {
              const r = accrocher(i);
              let p2 = r.point;
              // l'angle s'accroche (0°, 30°, 45°, 60°, 90°…) quand le bout n'est pas sur une accroche nommée
              if (!r.accroche || r.accroche.type === "grille" || r.accroche.type === "alignement") {
                const a = accrocherAngle(Math.atan2(i.modele[1] - p1[1], i.modele[0] - p1[0]) * 180 / Math.PI, ANGLES_TRAIT);
                const L = Math.hypot(i.modele[0] - p1[0], i.modele[1] - p1[1]);
                p2 = [p1[0] + L * Math.cos(a * Math.PI / 180), p1[1] + L * Math.sin(a * Math.PI / 180)];
                inviter(`${fr(a, 0)}°`, 0);
              } else inviter(r.accroche.nom || "", 0);
              E.trait.p2 = p2;
              apercu.trait(p1, p2);
              apercu.accroche(r.accroche && r.accroche.type !== "grille" ? r.accroche : null);
            },
            fin: () => { apercu.vider("accroche"); inviter(""); const t = E.trait; E.trait = null; finTrait(t.p1, t.p2); },
            annuler: () => { apercu.vider("trait"); apercu.vider("accroche"); E.trait = null; },
          };
        }
        if (E.outil === "enlever" && !b) {
          const p1 = accrocher(d0).point;
          return {
            glisser: (i) => { const q = accrocher(i).point; apercu.rectangle(p1, q); E.rect = [p1, q]; },
            fin: () => { apercu.rectangle(null); if (E.rect) trouRectangle(...E.rect); E.rect = null; },
            annuler: () => { apercu.rectangle(null); E.rect = null; },
          };
        }
        // tirer la poignée du milieu d'une arête de contour la cintre (le moteur règle l'arc au relâcher : « cintrer »)
        const ci = info.cible && info.cible.closest && info.cible.closest("[data-sq-cintre]");
        const ca = ci && E.sel !== null && !b && !E.saisie ? cote(ci.dataset.sqCintre) : null;
        if (ca && ca.arc) {
          const id = E.sel;
          return {
            glisser: (i) => apercu.cintre(ca.arc.a, i.modele, ca.arc.b),
            fin: (i) => { apercu.cintre(null); agir({ type: "cintrer", objet: id, arete: ca.arc.arete, point: i.modele, tolerance: 8 / vue.pxParMm() }, "Cintrer une arête"); },
            annuler: () => apercu.cintre(null),
          };
        }
        // glisser un objet le déplace (il s'accroche ; le calcul part au relâcher)
        const g = info.cible && info.cible.closest && info.cible.closest("g[data-sq-objet]");
        if (g && E.outil === "aucun" && !b && !E.saisie) {
          const id = +g.dataset.sqObjet;
          if (E.sel !== id) selectionner(id);
          return glisserObjet(id, d0);
        }
        return null;
      },
      loupe: ouvrirLoupe,
      // Enlever : une paroi de moins de 8 px sous le doigt ouvre la loupe dès l'appui (spec § 7.3)
      loupeTout(info) {
        if (info.type === "mouse" || E.outil !== "enlever" || E.brouillon) return false;
        const pe = surParoi(info);
        return !!pe && pe.tube.forme.t * vue.pxParMm() < 8 && ouvrirLoupe(info);
      },
      double() { if (!E.brouillon && !E.saisie) { vue.vueEntiere(); etatBarre(); } },
      pince() { apercu.vider("trait"); E.trait = null; },
    },
  });
  // la loupe (doigt) : un disque grossi au-dessus du doigt, le repère et le nom de l'accroche
  function ouvrirLoupe(info) {
    if (info.type === "mouse") return false;
    // Enlever sur la paroi d'un tube : l'accroche est l'angle rond (15°) sur le cercle extérieur ; ailleurs, la plus proche
    const pe = E.outil === "enlever" ? surParoi(info) : null;
    const r = pe ? { point: pe.point, accroche: { type: "quadrant", point: pe.point, nom: `paroi · ${fr(pe.angle, 0)}°` } } : accrocher(info);
    const paroi = pe ? pe.tube : objetsSous(zone, info.x, info.y, 2).map((s) => objetDoc(s.objet)).find((o) => o && o.forme.type === "tube");
    // grossie pour qu'une paroi mince y fasse au moins 24 px (26 : la marge de l'arrondi)
    const g = paroi ? Math.min(14, Math.max(3, 26 / Math.max(0.5, paroi.forme.t * vue.pxParMm()))) : 4;
    apercu.montrerLoupe(info.x, info.y, info.modele, r.accroche && r.accroche.type !== "grille" ? r.accroche : null, g);
    E.loupePoint = r;
    return true;
  }
  function glisserObjet(id, d0) {
    const o = objetDoc(id);
    if (!o) return null;
    const c = ((E.aff.accroches || {}).points || []).find((a) => a.type === "centre" && a.objet === id && a.copie === 0);
    const ref0 = o.forme.type === "demi_plan" ? o.forme.point : c ? c.point : o.pos || [0, 0];
    const hote = o.forme.type === "entaille" ? ((E.aff.accroches || {}).points || []).find((a) => a.type === "centre" && a.objet === o.forme.hote) : null;
    let fin = null;
    const gs = groupes(id);
    E.choix = 0;
    return {
      glisser(i) {
        if (hote) {
          // une entaille tourne autour de son tube (15°)
          const a = accrocherAngle(Math.atan2(i.modele[1] - hote.point[1], i.modele[0] - hote.point[0]) * 180 / Math.PI, ANGLES_RONDS);
          fin = { angle: (a + 360) % 360 };
          apercu.transformer(gs, { rotation: fin.angle - o.forme.angle, centre: hote.point });
          inviter(`${fr(fin.angle, 0)}°`, 0);
          return;
        }
        const brut = [ref0[0] + i.modele[0] - d0.modele[0], ref0[1] + i.modele[1] - d0.modele[1]];
        E.dernierGlisser = () => this.glisser(i);
        const r = accrocher({ ...i, modele: brut }, deLui(id));
        fin = { point: r.point, accroche: r.accroche, r };
        const t = [r.point[0] - ref0[0], r.point[1] - ref0[1]];
        for (const g of gs) {
          const k = +(g.dataset.sqCopie || 0);
          const rep = o.repeter;
          const tt = k && rep && rep.type === "miroir" ? [-t[0], t[1]] : k && rep && rep.type === "polaire" ? [0, 0] : t;
          apercu.transformer([g], { translation: tt });
        }
        apercu.accroche(r.accroche && r.accroche.type !== "grille" ? r.accroche : null, { alignements: r.alignements });
        inviter(`${r.accroche && r.accroche.nom ? r.accroche.nom + " · " : ""}y = ${fr(r.point[0])} ; z = ${fr(r.point[1])}`, 0);
      },
      fin: () => {
        apercu.vider("accroche");
        inviter("");
        E.dernierGlisser = null;
        if (!fin) { apercu.remettre(gs); return; }
        const deplace = (point) => {
          const d = copie(E.doc), x = objetDoc(id, d);
          if (fin.angle !== undefined) x.forme.angle = fin.angle;
          else if (x.forme.type === "demi_plan") x.forme.point = point;
          else if (x.lien && x.lien.type === "mediatrice") {
            const m = ((E.aff.accroches || {}).droites || []).find((l) => l.type === "mediatrice" && String(l.a) === String(x.lien.a) && String(l.b) === String(x.lien.b));
            if (m) {
              const n = m.direction, u = [n[1], -n[0]];
              x.lien.hauteur = Math.round(((point[0] - m.point[0]) * n[0] + (point[1] - m.point[1]) * n[1]) * 1000) / 1000;
              x.lien.decalage = Math.round(((point[0] - m.point[0]) * u[0] + (point[1] - m.point[1]) * u[1]) * 1000) / 1000;
            } else { delete x.lien; x.pos = point; }
          } else {
            // le point de référence de l'objet suit : pos (dans le repère de son hôte s'il en a un) avance du même pas
            x.pos = [(x.pos || [0, 0])[0] + point[0] - ref0[0], (x.pos || [0, 0])[1] + point[1] - ref0[1]];
          }
          return d;
        };
        valider(deplace(fin.point), "Déplacer", {}, () => { if (fin.r) proposerAutre(fin.r, (c) => valider(deplace(c.point), "Autre accroche")); });
      },
      annuler: () => { apercu.remettre(gs); apercu.vider("accroche"); inviter(""); },
    };
  }

  function survol(info) {
    E.type = "mouse";
    E.souris = [info.x, info.y];
    const b = E.brouillon;
    if (b && (b.sorte === "pose" || b.sorte === "copie")) { suivrePose(info); return; }
    if (b && b.sorte === "contour") { const r = accrocher(info); apercu.contour(b.points, r.point); apercu.accroche(r.accroche.type !== "grille" ? r.accroche : null); return; }
    if (E.outil === "couper" || E.outil === "enlever") { const r = accrocher(info); apercu.accroche(r.accroche && r.accroche.type !== "grille" ? r.accroche : null, { alignements: r.alignements }); return; }
  }

  function toucher(info) {
    E.type = info.type;
    if (info.type === "mouse") svg.focus({ preventScroll: true });
    const loupeOuverte = apercu.loupeOuverte();
    if (loupeOuverte) { apercu.cacherLoupe(); if (E.loupePoint) info = { ...info, modele: E.loupePoint.point }; }
    cacherLequel();
    fermerMenu();
    const b = E.brouillon;
    if (b && (b.sorte === "pose" || b.sorte === "copie")) { deposer(info); return; }
    if (b && b.sorte === "contour") {
      const r = accrocher(info);
      const p0 = b.points[0];
      if (p0 && b.points.length >= 3 && Math.hypot(...vue.versEcran(...p0).map((v, k) => v - vue.versEcran(...r.point)[k])) < (info.type === "mouse" ? 10 : 24)) { fermerContour(); return; }
      b.points.push(r.point);
      apercu.contour(b.points);
      placerBulles();
      return;
    }
    if (b && b.sorte === "coupe") {
      // (seules les cotes de la coupe en aperçu prennent le doigt : une autre pastille posée sur le côté à enlever — la
      //  désignation du profilé — ne doit pas ouvrir sa saisie à la place du choix du côté)
      const p = laPastille(info);
      if (p && (cote(p.dataset.sqCote) || {}).objet === b.id) { ouvrirSaisie(p.dataset.sqCote, info.type); return; }
      choisirCote(info.modele);
      return;
    }
    if (b && b.sorte === "tourner") return;
    if (E.outil === "couper") { inviter("Glissez pour tracer le trait"); return; }
    if (E.outil === "enlever") { enlever(info); return; }
    if (E.outil === "repeter") {
      const s = objetsSous(zone, info.x, info.y, info.type === "mouse" ? 2 : PROCHES_PX);
      if (s.length) { armer("aucun"); selectionner(s[0].objet); E.brouillon = { sorte: "repeter", objet: s[0].objet }; placerBulles(); }
      return;
    }
    if (E.outil === "ajouter") { armer("aucun"); return; }
    // une pastille (au doigt : à AIMANT px près) ouvre sa saisie
    const p = laPastille(info);
    if (p) { ouvrirSaisie(p.dataset.sqCote, info.type); return; }
    const sous = objetsSous(zone, info.x, info.y, info.type === "mouse" ? 2 : PROCHES_PX);
    // (une entrée par objet : son instance la plus proche du doigt — objetsSous les rend triées)
    const distincts = sous.filter((s, k) => sous.findIndex((x) => x.objet === s.objet) === k);
    // (un doigt posé DANS un trou vise le trou : la pièce qui le porte est dessous, la question ne se pose pas — sauf si la
    //  matière qui reste est à moins de PROCHES_PX du doigt : le flanc d'une entaille, la paroi du tube à côté ; spec § 7.4)
    const dansUnOutil = distincts.length && distincts[0].distance === 0 && distincts[0].role !== "plein";
    if (distincts.length >= 2 && info.type !== "mouse" && (!dansUnOutil || matiereProche(info.x, info.y, PROCHES_PX))) {
      demanderLequel(distincts.slice(0, 4), info.x, info.y, (c) => { const [o, k] = c.split(":").map(Number); selectionner(o, k || 0); });
      return;
    }
    if (distincts.length) {
      // toucher une copie sélectionne l'original ; la souris prend le plus proche
      if (E.etat === "explication") fermerExplication();
      selectionner(distincts[0].objet, distincts[0].copie);
      return;
    }
    if (E.sugg) { E.refusees.add(E.sugg.s.cle); cacherProposition(); }
    if (E.etat === "explication") { fermerExplication(); return; }
    selectionner(null);
  }
  // la matière DESSINÉE (le chemin du moteur) à moins de r px du point écran (x, y) : huit directions, sur quatre cercles
  // (r/4 … r) — une paroi de 3 px entre deux essais d'un seul cercle passait inaperçue (P11, vu le 07/12/2026) ; un test
  // d'affichage, rien n'est calculé de la section
  function matiereProche(x, y, r) {
    const mat = scene.querySelector("path[data-sq-matiere]");
    const m = mat && mat.getScreenCTM ? mat.getScreenCTM() : null;
    if (!m) return false;
    const inv = m.inverse();
    for (let k = 1; k <= 4; k++) {
      for (let i = 0; i < 8; i++) {
        const q = new DOMPoint(x + k * r / 4 * Math.cos(i * Math.PI / 4), y + k * r / 4 * Math.sin(i * Math.PI / 4));
        if (mat.isPointInFill(q.matrixTransform(inv))) return true;
      }
    }
    return false;
  }
  // la pastille visée : au doigt, la pastille VUE la plus proche (deux cibles de 44 px peuvent se recouvrir) ; à la
  // souris, celle sous le pointeur
  const laPastille = (info) => (info.type !== "mouse" ? pastilleProche(info.x, info.y) : null)
    || (info.cible && info.cible.closest ? info.cible.closest("[data-sq-cote]") : null);
  function pastilleProche(x, y) {
    let mieux = null, dmin = PROCHES_PX;
    for (const c of zone.querySelectorAll("[data-sq-cote]:not([hidden])")) {
      // (la distance à la pastille VUE, pas à sa cible de 44 px)
      const r = (c.firstElementChild || c).getBoundingClientRect();
      const d = Math.hypot(Math.max(r.left - x, 0, x - r.right), Math.max(r.top - y, 0, y - r.bottom));
      if (d < dmin) { dmin = d; mieux = c; }
    }
    return mieux;
  }
  // le clavier sur une pastille (Entrée, Espace : un clic sans pointeur) ouvre le champ sur place
  zone.addEventListener("click", (ev) => {
    const p = ev.target.closest && ev.target.closest("[data-sq-cote]");
    if (p && ev.detail === 0) ouvrirSaisie(p.dataset.sqCote, "clavier");
  }, { signal: sig });

  // ================================================================ expliquer un résultat sur le dessin (§ 10.3)
  function cleResultat(el) {
    if (el.dataset.sqW) return `W:${el.dataset.sqW}`;
    return el.dataset.sqRes;
  }
  function expliquer(cle, refaire = false) {
    if (!refaire && E.expl === cle) { fermerExplication(); return; }
    for (const g of scene.querySelectorAll("[data-sq-expl]")) g.style.display = "none";
    const g = scene.querySelector(`[data-sq-expl="${CSS.escape(cle)}"]`);
    const tpl = resultats.querySelector(`template[data-sq-formule="${CSS.escape(cle)}"]`);
    if (!g && !tpl) { if (!refaire) fermerExplication(); return; }
    if (g) g.style.display = "";
    const ex = resultats.querySelector("#sq-explication");
    if (ex) {
      ex.hidden = !tpl;
      ex.dataset.sqPour = cle;
      const f = ex.querySelector(".sq-formule");
      if (f) f.innerHTML = tpl ? tpl.innerHTML : "";
      // (la bande d'une ligne — fenêtre basse — défile de côté, le bouton touché l'a fait défiler : la formule s'y montre
      // entière)
      const c = ex.parentElement;
      if (tpl && c && c.scrollWidth > c.clientWidth + 1) {
        requestAnimationFrame(() => { c.scrollLeft += ex.getBoundingClientRect().left - c.getBoundingClientRect().left - 6; });
      }
    }
    for (const b of resultats.querySelectorAll("[data-sq-res], [data-sq-w]")) b.setAttribute("aria-pressed", cleResultat(b) === cle ? "true" : "false");
    E.expl = cle;
    if (E.etat !== "saisie") entrer("explication");
    vue.ajusterFixes(scene);
    // ses étiquettes (« avant : 550 · enlevée par ② », « v = … ») débordent parfois la vue entière : elle s'élargit
    if (g && vue.estEntiere()) {
      const r = g.getBBox();
      if (r.width > 0 || r.height > 0) vue.vueEntiereAvec([r.x, r.x + r.width, -(r.y + r.height), -r.y]);
    }
    encart();
    degager();
  }
  // l'explication passe devant les cotes : une pastille qui couvre une de ses étiquettes s'efface le temps de l'explication
  function degager() {
    for (const b of zone.querySelectorAll(".sq-pastille[data-sq-efface]")) b.removeAttribute("data-sq-efface");
    const g = E.expl && scene.querySelector(`[data-sq-expl="${CSS.escape(E.expl)}"]`);
    if (!g) return;
    const textes = [...g.querySelectorAll("text")].map((t) => t.getBoundingClientRect()).filter((r) => r.width > 0);
    for (const b of zone.querySelectorAll(".sq-pastille:not([hidden])")) {
      const r = (b.firstElementChild || b).getBoundingClientRect();
      if (textes.some((t) => t.left < r.right && r.left < t.right && t.top < r.bottom && r.top < t.bottom)) b.setAttribute("data-sq-efface", "");
    }
  }
  // l'encart grossi : la fibre a bougé de moins de 8 px à l'écran (spec § 10.3) — une loupe fixe, dans un coin vide
  function encart() {
    let boite = zone.querySelector(".sq-encart");
    const g = E.expl && scene.querySelector(`[data-sq-expl="${CSS.escape(E.expl)}"] [data-sq-encart]`);
    if (!g) { if (boite) boite.remove(); return; }
    const ecart = +g.dataset.sqEcart;
    if (!(ecart * vue.pxParMm() < 8)) { if (boite) boite.remove(); return; }
    if (!boite) {
      boite = document.createElement("div");
      boite.className = "sq-encart sq-ui";
      boite.setAttribute("data-sq-encart-vue", "");
      boite.innerHTML = '<svg class="sq-svg" preserveAspectRatio="none"></svg><span class="sq-encart-g"></span>';
      zone.append(boite);
    }
    const c = g.dataset.sqCentre.split(" ").map(Number), a = g.dataset.sqAutre.split(" ").map(Number);
    const n = apercu.encart(boite, c, a);
    // l'écart COTÉ dans l'encart (spec § 10.3 : « 5,106 », le texte du moteur), avec le grossissement
    const et = g.querySelector(".sq-et-ecart");
    boite.querySelector(".sq-encart-g").textContent = `${et && et.textContent ? et.textContent + " · " : ""}×${n}`;
    placerEncart(boite);
  }
  // la place VIDE : celle où l'encart cache le moins l'explication (ses étiquettes d'abord, ses traits, G), puis les bulles
  // et les cotes — une étiquette à moitié cachée est aussi illisible qu'une cachée —, puis la matière ; à égalité, en bas
  // à gauche (vu en 390 × 500 le 07/12/2026 : posé d'office en bas à gauche, il cachait « avant : » de la fibre d'origine)
  function placerEncart(boite) {
    const z = zone.getBoundingClientRect(), w = boite.offsetWidth, h = boite.offsetHeight, m = 10;
    const g = E.expl && scene.querySelector(`[data-sq-expl="${CSS.escape(E.expl)}"]`);
    const rects = (els, cout, plancher = 0) => els.map((e) => ({ r: e.getBoundingClientRect(), cout, plancher })).filter((x) => x.r.width > 0 && x.r.height > 0);
    const genes = [...rects(g ? [...g.querySelectorAll("text")] : [], 30, 0.5), ...rects(g ? [...g.querySelectorAll("line, path, circle")] : [], 6),
      ...rects([...zone.querySelectorAll("[data-sq-g]")], 15, 0.5),
      ...rects([...zone.querySelectorAll(".sq-ui:not([hidden]):not(.sq-encart), .sq-pastille:not([hidden]):not([data-sq-efface]) .sq-p")], 10, 0.5),
      ...rects([...scene.querySelectorAll("g[data-sq-objet]:not([data-sq-role=\"coupe\"])")], 2)];
    const milieu = (z.height - h) / 2;
    let mieux = null;
    [[m, z.height - h - m], [z.width - w - m, z.height - h - m], [m, m], [z.width - w - m, m], [m, milieu], [z.width - w - m, milieu]].forEach(([x, y], rang) => {
      let note = rang * 0.01;
      for (const { r, cout, plancher } of genes) {
        const l = Math.max(r.left, z.left + x), d = Math.min(r.right, z.left + x + w), t = Math.max(r.top, z.top + y), b = Math.min(r.bottom, z.top + y + h);
        if (d > l && b > t) note += cout * Math.max(plancher, ((d - l) * (b - t)) / Math.max(1, r.width * r.height));
      }
      if (!mieux || note < mieux.note) mieux = { x, y, note };
    });
    boite.style.left = `${Math.round(mieux.x)}px`;
    boite.style.top = `${Math.round(mieux.y)}px`;
    boite.style.bottom = "auto";
  }
  function fermerExplication() {
    if (!E.expl) return;
    E.expl = null;
    for (const g of scene.querySelectorAll("[data-sq-expl]")) g.style.display = "none";
    const ex = resultats.querySelector("#sq-explication");
    if (ex) ex.hidden = true;
    for (const b of resultats.querySelectorAll("[aria-pressed='true']")) b.setAttribute("aria-pressed", "false");
    const boite = zone.querySelector(".sq-encart");
    if (boite) boite.remove();
    degager();
    if (vue.estEntiere()) vue.vueEntiere();             // (sans la boîte de plus de l'explication)
    if (E.etat === "explication") entrer(E.sel !== null ? "selection" : E.doc.objets.length ? "repos" : "vide");
  }
  // la feuille des résultats (téléphone) : ouverte ou refermée — par la poignée, un glisser, ou un geste qui renvoie au
  // dessin (expliquer un résultat, choisir une opération, toucher un mot : on doit voir ce qu'on a touché)
  function feuilleOuverte(o) {
    resultats.toggleAttribute("data-sq-feuille", o);
    const p = resultats.querySelector('[data-sq-act="feuille"]');
    if (p) p.setAttribute("aria-expanded", String(o));
    if (!o) resultats.scrollTop = 0;
  }
  resultats.addEventListener("click", (ev) => {
    const f = ev.target.closest('[data-sq-act="feuille"]');
    if (f) { feuilleOuverte(!resultats.hasAttribute("data-sq-feuille")); return; }
    const m = ev.target.closest("[data-sq-mot]"), op = ev.target.closest("[data-sq-op]"), r = ev.target.closest("[data-sq-res], [data-sq-w]");
    if ((m || op || r) && resultats.hasAttribute("data-sq-feuille")) feuilleOuverte(false);
    if (m) { ouvrirSaisie(m.dataset.sqMot, ev.detail === 0 ? "clavier" : E.type); return; }
    if (op) { selectionner(+op.dataset.sqObjet); return; }
    if (r && !resultats.querySelector("[data-sq-vide]")) expliquer(cleResultat(r));
  }, { signal: sig });
  // au téléphone : glisser la bande vers le haut ouvre la feuille des résultats, vers le bas la referme (la bande porte
  // touch-action: pan-x ; un glisser que le navigateur reprend quand même finit en pointercancel : il est oublié)
  let tire = null;
  resultats.addEventListener("pointerdown", (ev) => { if (ev.pointerType !== "mouse") tire = { y: ev.clientY, id: ev.pointerId }; }, { signal: sig });
  resultats.addEventListener("pointercancel", () => { tire = null; }, { signal: sig });
  resultats.addEventListener("pointerup", (ev) => {
    if (!tire || ev.pointerId !== tire.id) return;
    const dy = ev.clientY - tire.y;
    tire = null;
    if (Math.abs(dy) < 40) return;
    const ouvrir = dy < 0;
    if (ouvrir === resultats.hasAttribute("data-sq-feuille")) return;
    if (!ouvrir && resultats.scrollTop > 0) return;
    feuilleOuverte(ouvrir);
  }, { signal: sig });

  // ================================================================ la barre d'outils, l'en-tête, le menu
  barre.addEventListener("click", (ev) => {
    const b = ev.target.closest("button");
    if (!b || b.getAttribute("aria-disabled") === "true") return;
    if (ev.detail === 0) E.type = "clavier";
    const o = b.dataset.sqOutil, a = b.dataset.sqAct;
    if (o === "repeter" && E.sel !== null) { armer("aucun"); selectionner(E.sel); E.brouillon = { sorte: "repeter", objet: E.sel }; placerBulles(); return; }
    if (o) { armer(E.outil === o ? "aucun" : o); if (o === "ajouter" && E.outil === "ajouter") formes.hidden = false; return; }
    if (a === "annuler") annuler();
    else if (a === "retablir") retablir();
    else if (a === "vue") { vue.vueEntiere(); etatBarre(); }
  }, { signal: sig });
  function annuler() {
    if (E.ip <= 0) return;
    if (E.saisie) fermerSaisie(false);
    abandonnerBrouillon();
    cacherProposition();
    const lib = E.pile[E.ip].libelle;
    E.ip -= 1;
    const d = E.pile[E.ip].d;
    envoyer(() => ({ d }), { sorte: "pile", apres: () => { toast(`Annulé${lib ? " : " + lib : ""}`, false, LIGNE_BREVE_MS); etatBarre(); } });
    etatBarre();
  }
  function retablir() {
    if (E.ip >= E.pile.length - 1) return;
    if (E.saisie) fermerSaisie(false);
    abandonnerBrouillon();
    E.ip += 1;
    const { d, libelle } = E.pile[E.ip];
    envoyer(() => ({ d }), { sorte: "pile", apres: () => { toast(`Rétabli${libelle ? " : " + libelle : ""}`, false, LIGNE_BREVE_MS); etatBarre(); } });
    etatBarre();
  }
  function ouvrirMenu(exemples = false) {
    menu.hidden = false;
    boutonMenu.setAttribute("aria-expanded", "true");
    const u = menu.querySelector('[data-sq-act="unite"]');
    if (u && E.doc.unite) u.textContent = `Unité · ${E.doc.unite}`;
    (menu.querySelector(exemples ? "[data-sq-exemple]" : "button, a") || menu).focus({ preventScroll: true });
  }
  function fermerMenu() { if (menu && !menu.hidden) { menu.hidden = true; boutonMenu.setAttribute("aria-expanded", "false"); } }
  $("[data-sq-entete]").addEventListener("click", (ev) => {
    if (ev.target.closest("[data-sq-exemple]")) return;     // (le menu les prend : voir plus bas)
    const b = ev.target.closest("[data-sq-act]");
    if (!b) return;
    const a = b.dataset.sqAct;
    if (a === "menu") { if (menu.hidden) ouvrirMenu(); else fermerMenu(); return; }
    if (a === "exemples") { if (menu.hidden) ouvrirMenu(true); else fermerMenu(); return; }
    if (a === "retour" || a === "formules") return;       // des liens : l'application navigue
    fermerMenu();
    if (a === "note_pdf") { notePdf(); return; }
    if (a === "vider") { armer("aucun"); E.sel = null; cacherProposition(); agir({ type: "vider" }, "Vider"); return; }
    if (a === "unite") { agir({ type: "unite" }, "Unité"); return; }
    if (a === "rho") { ouvrirSaisieLibre({ cle: "doc:rho", titre: "ρ (kg/m³)", unite: "kg/m³", saisie: String(E.doc.rho ?? 7850) }, (t) => agir({ type: "rho", valeur: t }, `ρ ${t}`)); return; }
    if (a === "copier_document") {
      const t = JSON.stringify(E.doc);
      if (navigator.clipboard && window.isSecureContext) navigator.clipboard.writeText(t).then(() => toast("Document copié"), () => toast("Copie refusée", true));
      else toast("Copie indisponible ici", true);
    }
  }, { signal: sig });
  // un exemple : le moteur rend son document (agir « exemple ») ; la vue se cadre dessus
  function exemple(cle) { agir({ type: "exemple", cle }, "Exemple", () => { E.vueFaite = false; vue.vueEntiere(); etatBarre(); }); }
  menu.addEventListener("click", (ev) => { const ex = ev.target.closest("[data-sq-exemple]"); if (ex) { ev.stopPropagation(); fermerMenu(); armer("aucun"); E.sel = null; cacherProposition(); exemple(ex.dataset.sqExemple); } }, { signal: sig });
  async function notePdf() {
    if (boutonPdf && boutonPdf.getAttribute("aria-disabled") === "true") { toast(boutonPdf.title || "Note indisponible", true); return; }
    const ed = await envoyer(() => ({ d: E.d, quoi: "note_pdf" }), { sorte: "note" });
    if (!ed) return;
    if (ed.fichier && telecharger) telecharger(ed.fichier.nom, { base64: ed.fichier.base64 }, ed.fichier.type);
    else toast(ed.message || "Note PDF indisponible", !ed.fichier);
  }

  // ================================================================ le clavier (PC) : raccourcis, cote active, ligne de commande
  coque.addEventListener("keydown", (ev) => {
    const t = ev.target;
    if (t.closest && (t.closest("#sq-saisie") || t.closest("#sq-commande"))) return;
    const ctrl = ev.ctrlKey || ev.metaKey;
    if (ctrl && (ev.key === "z" || ev.key === "Z") && !ev.shiftKey) { ev.preventDefault(); annuler(); return; }
    if (ctrl && (ev.key === "y" || ev.key === "Y" || ((ev.key === "z" || ev.key === "Z") && ev.shiftKey))) { ev.preventDefault(); retablir(); return; }
    if (ctrl || ev.altKey) return;
    if (ev.key === "Tab" && E.dernierGlisser && (gestes.enCours() || (E.brouillon && (E.brouillon.sorte === "pose" || E.brouillon.sorte === "copie")))) {
      ev.preventDefault();
      E.choix = (E.choix || 0) + 1;
      E.dernierGlisser();
      return;
    }
    if (ev.key === "Escape") { echap(); ev.preventDefault(); return; }
    if (ev.key === "Home") { ev.preventDefault(); vue.vueEntiere(); etatBarre(); return; }
    if (t.matches && t.matches("input, textarea, select")) return;
    if (ev.key === "Enter" && E.sugg && !E.saisie) { ev.preventDefault(); accepterProposition(); return; }
    if (ev.key === "Enter" && E.brouillon && E.brouillon.sorte === "coupe") { ev.preventDefault(); validerCoupe(); return; }
    if ((ev.key === "Delete" || ev.key === "Backspace") && E.sel !== null && !t.closest("[data-sq-cote]")) {
      ev.preventDefault();
      agir({ type: "supprimer", objet: E.sel }, `Supprimer ${(infoObjet(E.sel) || {}).nom || ""}`);
      E.sel = null;
      return;
    }
    if (ev.key.startsWith("Arrow") && E.sel !== null) {
      ev.preventDefault();
      const pas = ev.shiftKey ? 10 : 1;
      const v = { ArrowLeft: [-pas, 0], ArrowRight: [pas, 0], ArrowUp: [0, pas], ArrowDown: [0, -pas] }[ev.key];
      const d = copie(E.doc), x = objetDoc(E.sel, d);
      if (!x) return;
      if (x.forme.type === "demi_plan") x.forme.point = [x.forme.point[0] + v[0], x.forme.point[1] + v[1]];
      else if (x.lien) { x.lien.decalage = (x.lien.decalage || 0) + v[0]; x.lien.hauteur = (x.lien.hauteur || 0) + v[1]; }
      else x.pos = [(x.pos || [0, 0])[0] + v[0], (x.pos || [0, 0])[1] + v[1]];
      valider(d, "Déplacer");
      return;
    }
    // des chiffres tapés : la cote active (« on trace à la souris, puis on tape la cote »)
    if (/^[0-9.,-]$/.test(ev.key) && (E.active || (E.saisie === null && E.brouillon && E.brouillon.sorte === "coupe"))) {
      const cle = E.active || ((E.aff.cotes || []).find((c) => E.brouillon && c.objet === E.brouillon.id && c.repos) || {}).cle;
      if (cle && cote(cle)) { ev.preventDefault(); ouvrirSaisie(cle, "clavier", { initial: ev.key === "." ? "," : ev.key }); return; }
    }
    // une lettre : la ligne de commande
    if (/^[a-zA-Zàâéèêëîïôöùûüç]$/.test(ev.key) && !t.closest("[data-sq-menu]")) { ev.preventDefault(); ouvrirCommande(ev.key); }
  }, { signal: sig });
  function echap() {
    if (!menu.hidden) { fermerMenu(); return; }
    if (!lequel.hidden) { cacherLequel(); return; }
    if (E.brouillon) { abandonnerBrouillon(true); return; }
    if (E.sugg) { E.refusees.add(E.sugg.s.cle); cacherProposition(); return; }
    if (E.outil !== "aucun") { armer("aucun"); return; }
    if (E.expl) { fermerExplication(); return; }
    if (E.sel !== null) selectionner(null);
  }

  const champCmd = cmd.querySelector("input"), listeCmd = cmd.querySelector("[data-sq-completion]");
  let minuterieCmd = 0, choixCmd = -1;
  function ouvrirCommande(lettre) {
    const z = zone.getBoundingClientRect();
    const [x, y] = E.souris ? [E.souris[0] - z.left, E.souris[1] - z.top] : [z.width / 2, 60];
    cmd.style.transform = `translate(${Math.round(Math.min(Math.max(x, 8), z.width - 330))}px, ${Math.round(Math.min(Math.max(y + 16, 8), z.height - 200))}px)`;
    cmd.hidden = false;
    champCmd.value = lettre;
    champCmd.focus({ preventScroll: true });
    champCmd.setSelectionRange(1, 1);
    completer();
  }
  function fermerCommande() { if (!cmd.hidden) { cmd.hidden = true; listeCmd.innerHTML = ""; svg.focus({ preventScroll: true }); } }
  function completer() {
    clearTimeout(minuterieCmd);
    minuterieCmd = setTimeout(async () => {
      const texte = champCmd.value;
      const ed = await envoyer(() => ({ d: E.d, agir: { type: "completer", texte } }), { sorte: "completer" });
      if (!ed || cmd.hidden || champCmd.value !== texte) return;
      choixCmd = -1;
      listeCmd.innerHTML = (ed.completions || []).map((c, i) => `<li role="option" data-sq-completion-i="${i}" data-sq-texte="${esc(c.texte)}"><b>${esc(c.texte)}</b><span>${esc(c.phrase)}</span></li>`).join("");
    }, 120);
  }
  champCmd.addEventListener("input", completer, { signal: sig });
  champCmd.addEventListener("keydown", (ev) => {
    const items = [...listeCmd.querySelectorAll("li")];
    if (ev.key === "Escape") { ev.preventDefault(); ev.stopPropagation(); fermerCommande(); return; }
    if (ev.key === "ArrowDown" || ev.key === "ArrowUp") {
      ev.preventDefault();
      if (!items.length) return;
      choixCmd = (choixCmd + (ev.key === "ArrowDown" ? 1 : -1) + items.length) % items.length;
      items.forEach((li, i) => li.setAttribute("aria-selected", i === choixCmd ? "true" : "false"));
      return;
    }
    if (ev.key === "Enter") {
      ev.preventDefault();
      const texte = choixCmd >= 0 && items[choixCmd] ? items[choixCmd].dataset.sqTexte : champCmd.value.trim();
      fermerCommande();
      if (texte) agir({ type: "commande", texte }, texte, () => { E.vueFaite = false; vue.vueEntiere(); etatBarre(); });
    }
  }, { signal: sig });
  listeCmd.addEventListener("click", (ev) => {
    const li = ev.target.closest("li[data-sq-texte]");
    if (!li) return;
    const texte = li.dataset.sqTexte;
    fermerCommande();
    agir({ type: "commande", texte }, texte, () => { E.vueFaite = false; vue.vueEntiere(); etatBarre(); });
  }, { signal: sig });
  // le dernier pointeur (doigt ou souris) décide de la saisie : le pavé au doigt, le champ sur place à la souris
  coque.addEventListener("pointerdown", (ev) => { E.type = ev.pointerType || "mouse"; }, { capture: true, signal: sig });
  coque.addEventListener("keydown", (ev) => { if (ev.key === "Enter" || ev.key === " ") E.type = "clavier"; }, { capture: true, signal: sig });
  // un clic hors du menu le referme
  coque.addEventListener("pointerdown", (ev) => {
    if (menu && !menu.hidden && !ev.target.closest("[data-sq-menu]") && !ev.target.closest('[data-sq-act="menu"], [data-sq-act="exemples"]')) fermerMenu();
    if (!cmd.hidden && !ev.target.closest("#sq-commande")) fermerCommande();
  }, { capture: true, signal: sig });

  // ================================================================ le départ
  function appliquer(r) {
    if (!r || !r.editeur || sig.aborted) return;
    recevoir(r.editeur, "valide", "");
  }
  if (reponse) appliquer(reponse);
  else envoyer(() => ({ d: "" }), { libelle: "" });
  // (la première réponse ne connaissait pas la place du dessin : ses étiquettes sont reposées pour elle, sans pas d'historique)
  if (reponse && reponse.editeur && ((reponse.editeur.document || {}).objets || []).length) envoyer(() => ({ d: E.d }), { sorte: "cadre" });

  return {
    appliquer,
    fermer: () => arret.abort(),
    vivant: () => !sig.aborted && coque.isConnected,
  };
}
