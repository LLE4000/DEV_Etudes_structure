// LES SOUDURES EN UNE PHRASE (disposition « phrase » : body[data-disposition="phrase"]) : la phrase dit le cas, chaque
// mot se touche et ouvre son éditeur ; le dessin et la phrase se répondent ; une seule carte de résultat.
// Ce fichier est la COUCHE D'INTERACTION. Il ne calcule rien : le moteur Python rend la phrase, les éditeurs (leurs
// champs data-chemin), le dessin et la carte (docs : SOUDURES_SPEC § 4, § 5, § 7, § 15). Il n'écrit dans la page que
// des états d'affichage (quel mot est ouvert, où se pose la bulle) et n'envoie que des « modifier ».
//
// LA COUTURE (js/etabli.js, gaté par body[data-disposition="phrase"]) :
//   monterPhrase({ donnees, stage, resultat, envoyer, relire, toast, signal }) → { toile(), fermer() }
//     donnees, stage, resultat   les trois zones (#donnees, #stage, #resultat) ; l'établi les refait à chaque réponse ;
//     envoyer({ chemin, valeur }) → Promise<réponse | null> : un « modifier » (chemin « a/b/c » ou tableau) ;
//     relire() → Promise : un « calculer » sans modification (la toile a changé de taille) ;
//     toast(texte, erreur?) ; signal : l'AbortSignal du montage (tout écouteur tombe avec lui).
//     toile() → { largeur, hauteur } : la taille de la toile AU REPOS (px, feuille fermée), que chaque requête porte au
//     moteur (le dessin est rendu à cette taille : traits et textes en px).
//
// CE QUE CE FICHIER LIT (le contrat, § 15 de la spec, complété) :
//   #donnees #sdr-phrase[data-sd-chaine="mot mot…"][data-sd-debut="mot"][data-sd-neuf]
//     .sdr-mot[data-sd-mot][data-etat="ok|vide|refus"]  (des <button>) ; aria-expanded est posé ici ; un mot qui
//     BASCULE sans éditeur porte data-sd-bascule='{"chemin","valeur"}' (« 3 passes ⇄ »).
//   #donnees #sdr-editeur > section.sdr-ed[data-sd-ed="<mot>"] : l'éditeur de chaque mot (rendus tous, cachés).
//     input[data-chemin][data-sd-champ][data-sorte="nombre"][inputmode="decimal"] ; [data-sd-echo] du dessin le suit ;
//     [data-sd-facultatif] : un champ que la chaîne « Suivant › » ne parcourt pas (on le touche) ;
//     button[data-sd-act="suivant|ok|fermer"] ; button[data-sd-sens="-|+"][data-sd-pour="<champ>"] ;
//     button[data-chemin][data-valeur] (un choix : l'établi l'envoie) ; [data-sd-tuile], [data-sd-suite] (un choix
//     qui fait avancer la chaîne : envoyé ici) ; details[data-sd-pli] (gardé ouvert) ;
//     input[data-sd-cherche] + [data-sd-ligne="<nom>"] (la recherche ne lit que ce nom) ; un filtre de famille :
//     button[data-sd-famille] SANS data-sd-ligne (une ligne peut porter data-sd-famille : c'est elle qu'on filtre) ;
//     [data-suite] (plan.js : les gorges proposées) lancé à l'ouverture.
//   #stage .view.on : voir js/soudures_dessin.js. #resultat .sdr-carte : voir js/soudures_carte.js.
//
// L'ÉTAT D'AFFICHAGE est porté par .bench (qui survit aux réponses) : la feuille de style le lit tout de suite après
// chaque réponse, sans éclair : data-sd-ouvert (le mot ouvert), data-sd-champ (le champ actif), data-sd-mode
// (bulle | feuille), data-sd-pave (oui | non), data-sd-carte, data-sd-calcul ; --sdr-ed-x, --sdr-ed-y, --sdr-ed-hmax
// (la bulle d'un mot), --sdr-feuille-h, --sdr-zone-h (la feuille et son pavé : le dessin se range au-dessus).
import { monterPave } from "./pave.js";
import { cablerDessin } from "./soudures_dessin.js";
import { cablerCarte } from "./soudures_carte.js";

const FEUILLE_MQ = "(pointer: coarse), (max-width: 700px)";
const MARGE = 8;                 // px : une bulle reste à cette distance des bords de la fenêtre
const ECHO_ESPACE = " ";    // l'espace fine des milliers
// la toile au repos a changé de plus de 5 % depuis le dernier dessin (le premier dessin est demandé avant que la phrase
// et la carte n'occupent leur place ; une rotation) : le dessin est relu, ses textes reprennent leur taille en px. Une
// ligne de phrase en plus (28 px sur 580) n'y suffit pas.
const ECART_RELIRE = 0.05;

// le texte tapé, écrit comme la phrase l'écrit (virgule, vrai signe moins, milliers) : un ÉCHO, pas un calcul. Le serveur
// lit « 2.5 » comme « 2,5 » : l'écho aussi (avant le 18/12/2026, « 2.5 » et « -1.5 » restaient tels quels jusqu'à la
// réponse) ; « − » tapé (ou collé depuis le site) est le même signe que « - »
export function texteEcho(brut) {
  const t = String(brut ?? "").trim();
  if (!t) return "";
  const m = /^([-−]?)(\d*)([.,]?\d*)$/.exec(t.replace(/\s/g, ""));
  if (!m) return t;
  const ent = m[2].replace(/\B(?=(\d{3})+(?!\d))/g, ECHO_ESPACE);
  return `${m[1] ? "−" : ""}${ent}${m[3].replace(".", ",")}`;
}

// une recherche sans accents ni casse ; « × » et « x », « , » et « . » se valent
export function normaliser(t) {
  return String(t ?? "").normalize("NFD").replace(/[̀-ͯ]/g, "").toLowerCase()
    .replace(/×/g, "x").replace(/\./g, ",").replace(/\s+/g, " ").trim();
}

export function monterPhrase(ctx) {
  const { donnees, stage, resultat, envoyer, relire, toast, signal } = ctx;
  const bench = donnees.closest(".bench") || document.querySelector(".bench");
  const fini = () => signal.aborted;
  const image = (f) => requestAnimationFrame(() => { if (!fini()) f(); });
  const mqFeuille = matchMedia(FEUILLE_MQ);
  const enFeuille = () => mqFeuille.matches;
  const $ = (s, r = donnees) => r.querySelector(s);

  // ------------------------------------------------------------------ ce qui survit aux réponses
  let ouvert = "";          // le mot dont l'éditeur est ouvert
  let champActif = "";      // son champ actif (data-sd-champ)
  let pave = null;          // le pavé monté (au doigt, éditeur ouvert avec des champs numériques)
  let apresReponse = null;  // { ouvrir: mot } : à faire quand la réponse d'un choix arrive
  let neufVu = false;       // la note neuve a ouvert la feuille des pièces une fois
  const plisOuverts = new Set();   // « mot:pli » des replis ouverts dans les éditeurs
  let suiteLancee = "";     // le mot dont les gorges proposées ont été lancées (une fois par ouverture)
  let tailleVue = null;     // la taille de la toile qu'a reçue le dernier dessin

  bench.dataset.sdMode = enFeuille() ? "feuille" : "bulle";
  // la section ouverte se MONTRE par une règle de style posée ici (elle survit aux réponses) : quand l'établi refait les
  // données et rend le focus au champ en cours de frappe, ce champ est déjà visible — un attribut posé après coup
  // arriverait trop tard (le focus d'un champ caché se perd)
  const styleOuvert = document.createElement("style");
  styleOuvert.id = "sdr-style-ouvert";
  document.head.appendChild(styleOuvert);
  const zonePave = document.createElement("div");
  zonePave.className = "sdr-pave";
  zonePave.hidden = true;
  bench.appendChild(zonePave);

  const dessin = cablerDessin({ bench, stage, resultat, envoyer, signal, toast,
    ouvrirMot: (mot, champ) => ouvrirMot(mot, champ),
    ouvrirVolet: (pli, ligne) => carte.ouvrirVolet(pli, ligne),
    fermerEditeur: () => fermerMot({ valider: true }),
    flash: (mot) => flash(mot), lier: (mot) => lier(mot),
    // le dessin refait pendant qu'on tape : la cote reprend l'écho de la frappe en cours
    surDessin: () => { const a = document.activeElement; if (a && a.matches && a.matches("#sdr-editeur input[data-sd-champ]")) echo(a); } });
  const carte = cablerCarte({ bench, resultat, signal, avantOuverture: () => { fermerMot({ valider: true }); dessin.fermerBulle(); } });

  // ------------------------------------------------------------------ lire la phrase et ses éditeurs
  const phrase = () => $("#sdr-phrase");
  const motEl = (mot) => $(`.sdr-mot[data-sd-mot="${CSS.escape(mot)}"]`);
  const section = (mot) => (mot ? $(`#sdr-editeur .sdr-ed[data-sd-ed="${CSS.escape(mot)}"]`) : null);
  const visible = (el) => !!el && el.isConnected && el.checkVisibility({ visibilityProperty: true, opacityProperty: true });
  const estNumerique = (el) => !!el && el.matches && el.matches('input[inputmode="decimal"], input[inputmode="numeric"], input[inputmode="none"][data-sorte="nombre"]');
  // les champs d'un éditeur, dans l'ordre de lecture : ceux qu'on voit (un repli fermé cache les siens)
  const champsDe = (sec) => (sec ? [...sec.querySelectorAll("input[data-sd-champ]")].filter((c) => !c.disabled && visible(c)) : []);
  // … et ceux que la chaîne « Suivant › » parcourt : un champ FACULTATIF (data-sd-facultatif : Vx et Mz à côté de Vy, le
  // décalage du point) se touche, la chaîne passe à côté — sauf si l'on y est
  const chaineDe = (sec, ici = null) => champsDe(sec).filter((c) => c === ici || !c.hasAttribute("data-sd-facultatif"));
  function chaine() {
    const p = phrase();
    return ((p && p.dataset.sdChaine) || "").split(/\s+/).filter((m) => m && motEl(m) && section(m));
  }
  function motSuivant(mot) {
    const c = chaine(), i = c.indexOf(mot);
    return i >= 0 && i < c.length - 1 ? c[i + 1] : null;
  }
  function motPrecedent(mot) {
    const c = chaine(), i = c.indexOf(mot);
    return i > 0 ? c[i - 1] : null;
  }
  // le champ courant : celui qui a le focus dans l'éditeur ouvert, sinon le champ retenu, sinon le premier
  function champCourant() {
    const sec = section(ouvert);
    if (!sec) return null;
    const a = document.activeElement;
    if (a && sec.contains(a) && a.matches("input[data-sd-champ], input[data-sd-cherche]")) return a;
    const champs = champsDe(sec);
    return champs.find((c) => c.dataset.sdChamp === champActif) || champs[0] || sec.querySelector("input[data-sd-cherche]") || null;
  }
  // y a-t-il une suite après ce champ (un autre champ, ou le mot suivant de la chaîne) ?
  function aUneSuite(c) {
    if (!c || c.matches("input[data-sd-cherche]")) return false;
    const champs = chaineDe(section(ouvert), c);
    return champs.indexOf(c) < champs.length - 1 || !!motSuivant(ouvert);
  }

  // ------------------------------------------------------------------ l'état d'affichage (sur .bench)
  function poserEtat() {
    const ed = $("#sdr-editeur");
    if (ouvert && (!section(ouvert) || !motEl(ouvert))) { ouvert = ""; champActif = ""; }
    bench.dataset.sdOuvert = ouvert;
    bench.dataset.sdChamp = ouvert ? champActif : "";
    donnees.querySelectorAll(".sdr-mot[data-sd-mot]").forEach((m) => {
      if (m.dataset.sdBascule) return;      // (un mot qui bascule n'ouvre rien)
      m.setAttribute("aria-expanded", m.dataset.sdMot === ouvert ? "true" : "false");
      m.setAttribute("aria-controls", "sdr-editeur");
    });
    styleOuvert.textContent = ouvert ? `body[data-disposition="phrase"] .bench #sdr-editeur .sdr-ed[data-sd-ed="${CSS.escape(ouvert)}"] { display: flex; }` : "";
    if (ed) ed.dataset.sdMot = ouvert;
    dessin.allumer(ouvert, ouvert ? champActif : "");
    dessin.recadrer(enFeuille() ? ouvert : "");
    poserLiens();
    const sec = section(ouvert);
    const numerique = !!sec && !!sec.querySelector('input[inputmode="decimal"], input[inputmode="numeric"], input[inputmode="none"]');
    bench.dataset.sdPave = numerique && enFeuille() ? "oui" : "non";
    // « Suivant › » : seulement s'il y a une suite (au dernier champ du dernier mot, « OK » reste seul)
    if (sec) {
      const b = sec.querySelector('[data-sd-act="suivant"]');
      if (b) b.hidden = !(motSuivant(ouvert) || chaineDe(sec).length > 1);
    }
  }

  // ------------------------------------------------------------------ ouvrir, fermer un mot
  function ouvrirMot(mot, champ = null, { focus = true } = {}) {
    if (fini() || !motEl(mot) || !section(mot)) return false;
    if (ouvert && ouvert !== mot) fermerMot({ valider: true, garderFocus: true });
    dessin.fermerBulle();
    carte.replier();
    ouvert = mot;
    champActif = champ || "";
    if (suiteLancee !== mot) suiteLancee = "";
    poserEtat();
    rouvrirPlis();
    placer();
    const m = motEl(mot);
    // la phrase défile pour garder le mot ouvert sous les yeux (une ligne qui défile, en fenêtre basse)
    m.scrollIntoView({ block: "nearest", inline: "center" });
    lancerSuite();
    if (focus) donnerFocus(champ);
    else if (enFeuille()) monterLePave();
    return true;
  }
  // le focus : le champ demandé (ou le premier) ; au doigt, le pavé s'y attache AVANT le focus (le clavier du système
  // ne s'ouvre pas) ; sans champ, le premier choix (au clavier) ou rien (au doigt)
  function donnerFocus(champ) {
    const sec = section(ouvert);
    if (!sec) return;
    const champs = champsDe(sec);
    const c = (champ && champs.find((x) => x.dataset.sdChamp === champ)) || chaineDe(sec)[0] || champs[0] || sec.querySelector("input[data-sd-cherche]");
    if (c) {
      champActif = c.dataset.sdChamp || "";
      bench.dataset.sdChamp = champActif;
      if (enFeuille() && estNumerique(c)) { monterLePave(); pave.attacher(c); }
      else c.focus({ preventScroll: true });
      return;
    }
    fermerLePave();
    if (!enFeuille()) {
      const b = sec.querySelector("button:not([hidden]):not(:disabled):not([data-sd-act=fermer]), summary");
      if (b) b.focus({ preventScroll: true });
    }
  }
  // fermer : ``valider`` — le champ quitté part au moteur (le « focusout » de l'établi l'envoie) ; sinon il reprend sa
  // valeur (Échap, Annuler) ; ``garderFocus`` : on passe à un autre mot, le focus n'est pas rendu au mot
  function fermerMot({ valider = true, garderFocus = false } = {}) {
    if (!ouvert) return;
    const mot = ouvert, sec = section(mot);
    const a = document.activeElement;
    if (sec && a && sec.contains(a)) {
      if (!valider && a.matches("input[data-chemin]")) a.value = a.defaultValue;
      a.blur();
    }
    ouvert = "";
    champActif = "";
    fermerLePave();
    poserEtat();
    if (!garderFocus && !enFeuille()) { const m = motEl(mot); if (m) m.focus({ preventScroll: true }); }
  }
  // « Suivant › » : le champ suivant de l'éditeur ; au dernier, le mot suivant de la chaîne ; au bout, OK
  function suivant(depuis = null) {
    const sec = section(ouvert);
    if (!sec) return;
    const c = depuis || champCourant();
    const champs = chaineDe(sec, c);
    const i = champs.indexOf(c);
    if (i >= 0 && i < champs.length - 1) { allerAuChamp(champs[i + 1]); return; }
    const m = motSuivant(ouvert);
    if (m) { ouvrirMot(m); return; }
    fermerMot({ valider: true });
  }
  function precedent(depuis) {
    const sec = section(ouvert);
    const champs = chaineDe(sec, depuis);
    const i = champs.indexOf(depuis);
    if (i > 0) { allerAuChamp(champs[i - 1]); return; }
    const m = motPrecedent(ouvert);
    if (m) {
      ouvrirMot(m, null, { focus: false });
      const cs = chaineDe(section(m));
      if (cs.length) allerAuChamp(cs[cs.length - 1]); else donnerFocus(null);
    }
  }
  function allerAuChamp(c) {
    champActif = c.dataset.sdChamp || "";
    bench.dataset.sdChamp = champActif;
    if (enFeuille() && estNumerique(c)) { monterLePave(); pave.attacher(c); }
    else c.focus({ preventScroll: true });
  }

  // ------------------------------------------------------------------ le pavé (au doigt)
  // (le pavé partagé attache le champ tout de suite et ne le focalise qu'après son retour, 55889ca : le « focusin » qui
  // suit trouve « pave » déjà affecté — l'écran n'en monte plus un second, sans drapeau de montage)
  function monterLePave() {
    if (pave || !enFeuille()) return;
    const sec = section(ouvert);
    if (!sec || !sec.querySelector('input[inputmode="decimal"], input[inputmode="numeric"], input[inputmode="none"]')) return;
    zonePave.hidden = false;
    pave = creerPave();
  }
  function creerPave() {
    return monterPave(zonePave, {
      champ: () => champCourant(),
      suivant: (c) => aUneSuite(c),
      surSuivant: (c) => suivant(c),
      surValider: (c) => {
        if (c && c.matches("input[data-sd-cherche]")) { choisirSeuleLigne(c); return; }
        fermerMot({ valider: true });
      },
      surAnnuler: () => fermerMot({ valider: false }),
    });
  }
  function fermerLePave() {
    if (pave) { pave.fermer(); pave = null; }
    zonePave.hidden = true;
  }

  // ------------------------------------------------------------------ poser l'éditeur : une bulle sous le mot (PC), une
  // feuille au doigt (la feuille de style la pose en bas ; la hauteur occupée est annoncée pour que le dessin se range
  // au-dessus)
  function placer() {
    const mode = enFeuille() ? "feuille" : "bulle";
    bench.dataset.sdMode = mode;
    if (!ouvert) return;
    if (mode === "bulle") {
      const m = motEl(ouvert), sec = section(ouvert);
      if (!m || !sec) return;
      const r = m.getBoundingClientRect();
      // (la bulle s'arrête avant la carte épinglée à droite : elle ne cache jamais le résultat ni ses boutons)
      const c = resultat.getBoundingClientRect();
      const droite = c.width && c.left > innerWidth / 2 && getComputedStyle(resultat.closest(".panel") || resultat).position !== "fixed" ? c.left : innerWidth;
      const l = Math.min(sec.offsetWidth || 420, droite - 2 * MARGE);
      const x = Math.round(Math.min(Math.max(MARGE, r.left - 12), Math.max(MARGE, droite - l - MARGE)));
      const y = Math.round(r.bottom + 6);
      bench.style.setProperty("--sdr-ed-x", `${x}px`);
      bench.style.setProperty("--sdr-ed-y", `${y}px`);
      bench.style.setProperty("--sdr-ed-hmax", `${Math.max(160, innerHeight - y - MARGE)}px`);
    }
  }
  // la hauteur de la feuille ouverte (éditeur + pavé) : le dessin se range au-dessus
  const mesure = new ResizeObserver(() => {
    if (fini()) return;
    const sec = section(ouvert);
    const zone = zonePave.hidden || bench.dataset.sdPave !== "oui" ? 0 : zonePave.getBoundingClientRect().height;
    const h = ouvert && enFeuille() && sec ? sec.getBoundingClientRect().height + zone : 0;
    bench.style.setProperty("--sdr-zone-h", `${Math.round(zone)}px`);
    bench.style.setProperty("--sdr-feuille-h", `${Math.round(h)}px`);
  });
  mesure.observe(zonePave);
  signal.addEventListener("abort", () => mesure.disconnect(), { once: true });
  function suivreSection() {
    mesure.disconnect();
    mesure.observe(zonePave);
    const sec = section(ouvert);
    if (sec) mesure.observe(sec);
  }

  // ------------------------------------------------------------------ les replis des éditeurs, gardés d'une réponse à l'autre
  donnees.addEventListener("toggle", (ev) => {
    const d = ev.target;
    if (!(d instanceof HTMLDetailsElement) || !d.dataset.sdPli) return;
    const sec = d.closest(".sdr-ed");
    const cle = `${sec ? sec.dataset.sdEd : ""}:${d.dataset.sdPli}`;
    if (d.open) plisOuverts.add(cle); else plisOuverts.delete(cle);
    if (sec && sec.dataset.sdEd === ouvert) placer();
  }, { capture: true, signal });
  function rouvrirPlis() {
    donnees.querySelectorAll("details[data-sd-pli]").forEach((d) => {
      const sec = d.closest(".sdr-ed");
      if (plisOuverts.has(`${sec ? sec.dataset.sdEd : ""}:${d.dataset.sdPli}`)) d.open = true;
    });
  }

  // ------------------------------------------------------------------ les gorges proposées : lancées à l'ouverture
  function lancerSuite() {
    const sec = section(ouvert);
    if (!sec || suiteLancee === ouvert) return;
    const b = sec.querySelector("[data-suite]:not(:disabled)");
    if (!b) return;
    let d = null;
    try { d = JSON.parse(b.dataset.suite); } catch (e) { return; }
    const sortie = d && d.sortie ? document.querySelector(d.sortie) : null;
    if (sortie && sortie.children.length) return;
    suiteLancee = ouvert;
    b.click();     // js/plan.js la joue (une barre de progression, une lecture par gorge)
  }

  // ------------------------------------------------------------------ après chaque réponse : les cadres sont neufs
  function apresDonnees() {
    if (fini()) return;
    const p = phrase();
    // (au clavier : le mot qui avait le focus a été refait par la réponse — le focus revient au mot neuf)
    if (motFocus && !ouvert && (!document.activeElement || document.activeElement === document.body) && motEl(motFocus)) motEl(motFocus).focus({ preventScroll: true });
    poserEtat();
    rouvrirPlis();
    suivreSection();
    if (ouvert) {
      placer();
      // le champ que l'établi a repris (son focus, sa frappe) — ou, le focus perdu (un choix de l'éditeur refait), le
      // champ retenu : au doigt, le pavé s'y rattache
      const sec = section(ouvert);
      const a = document.activeElement;
      const c = champCourant();
      if (c && (!a || a === document.body || !sec.contains(a))) {
        if (enFeuille() && estNumerique(c)) { monterLePave(); if (pave) pave.attacher(c); }
        else if (!enFeuille()) c.focus({ preventScroll: true });
      } else if (enFeuille()) {
        monterLePave();
        if (pave && c && estNumerique(c)) pave.attacher(c);
      }
      lancerSuite();
    }
    // la note neuve : la feuille des pièces s'ouvre seule, une fois
    if (p && p.dataset.sdNeuf !== undefined && !neufVu && !ouvert) {
      neufVu = true;
      if (motEl("piece")) ouvrirMot("piece", null, { focus: !enFeuille() });
    }
    if (apresReponse) {
      const a = apresReponse;
      apresReponse = null;
      if (a.ouvrir && motEl(a.ouvrir)) ouvrirMot(a.ouvrir);
      else if (a.ouvrir === null) fermerMot({ valider: true });
    }
    filtrerTout();
  }
  const veilleDonnees = new MutationObserver(apresDonnees);
  veilleDonnees.observe(donnees, { childList: true });
  signal.addEventListener("abort", () => veilleDonnees.disconnect(), { once: true });

  // ------------------------------------------------------------------ les gestes de la phrase et des éditeurs
  donnees.addEventListener("click", (ev) => {
    const t = ev.target;
    const mot = t.closest(".sdr-mot[data-sd-mot]");
    if (mot) {
      ev.stopPropagation();
      // un mot qui BASCULE (« 3 passes ⇄ » : data-sd-bascule = {chemin, valeur}) : un toucher l'envoie, sans éditeur
      const b = mot.dataset.sdBascule ? (() => { try { return JSON.parse(mot.dataset.sdBascule); } catch (e) { return null; } })() : null;
      if (b && b.chemin) {
        fermerMot({ valider: true, garderFocus: true });
        envoyer({ chemin: b.chemin, valeur: b.valeur }).then(() => { if (!fini()) flash(mot.dataset.sdMot); });
        return;
      }
      if (ouvert === mot.dataset.sdMot) fermerMot({ valider: true }); else ouvrirMot(mot.dataset.sdMot);
      return;
    }
    const act = t.closest("[data-sd-act]");
    if (act && act.closest("#sdr-editeur")) {
      ev.stopPropagation();
      const a = act.dataset.sdAct;
      if (a === "fermer") fermerMot({ valider: true });
      else if (a === "ok") fermerMot({ valider: true });
      else if (a === "suivant") suivant();
      return;
    }
    const sens = t.closest("button[data-sd-sens]");
    if (sens) { ev.stopPropagation(); choisirSens(sens); return; }
    const fam = t.closest("button[data-sd-famille]:not([data-sd-ligne])");
    if (fam && fam.closest("#sdr-editeur")) {
      ev.stopPropagation();
      fam.setAttribute("aria-pressed", fam.getAttribute("aria-pressed") === "true" ? "false" : "true");
      filtrer(fam.closest(".sdr-ed"));
      return;
    }
    // une tuile, un choix qui fait avancer la chaîne : envoyé ICI (l'établi ne le voit pas) — à la réponse, le mot qui
    // suit s'ouvre (la tuile : le premier mot à régler, data-sd-debut ; un choix : le mot suivant de la chaîne)
    const choix = t.closest("button[data-chemin][data-valeur][data-sd-tuile], button[data-chemin][data-valeur][data-sd-suite]");
    if (choix && !choix.disabled) {
      ev.stopPropagation();
      const tuile = choix.hasAttribute("data-sd-tuile");
      const depuis = ouvert;
      envoyer({ chemin: choix.dataset.chemin, valeur: choix.dataset.valeur }).then((r) => {
        if (!r || fini()) return;
        const p = phrase();
        // (un choix peut nommer le mot qui suit : « 2 plats symétriques » ouvre le mot charge, on tape le total ; et le
        // champ : « un arc » rouvre le mot forme sur « centré à », data-sd-suite="forme:ang0")
        const [vers, champ] = String(tuile ? (p && p.dataset.sdDebut) || chaine()[0] : (choix.dataset.sdSuite || motSuivant(depuis) || "")).split(":");
        if (vers && motEl(vers)) ouvrirMot(vers, champ || null);
        else fermerMot({ valider: true });
      });
      return;
    }
    // un bouton d'une bulle ou de la carte qui ouvre un mot sur un champ (« Gorge… », « Longueur… »)
    const ouvre = t.closest("[data-sd-ouvrir]");
    if (ouvre) { ev.stopPropagation(); ouvrirMot(ouvre.dataset.sdOuvrir, ouvre.dataset.sdChamp || null); }
  }, { capture: true, signal });

  // au doigt : le pavé se pose sur le champ touché AVANT son focus (le clavier du système ne s'ouvre pas)
  donnees.addEventListener("pointerdown", (ev) => {
    const c = ev.target.closest && ev.target.closest("#sdr-editeur input[data-sd-champ], #sdr-editeur input[data-sd-cherche]");
    if (!c || !enFeuille() || !estNumerique(c)) return;
    monterLePave();
    if (pave) pave.attacher(c);
  }, { capture: true, signal });
  donnees.addEventListener("focusin", (ev) => {
    const c = ev.target.closest && ev.target.closest("#sdr-editeur input[data-sd-champ]");
    if (!c) return;
    const sec = c.closest(".sdr-ed");
    if (sec && sec.dataset.sdEd !== ouvert) return;
    champActif = c.dataset.sdChamp || "";
    bench.dataset.sdChamp = champActif;
    // (après commun.viderAuFocus, posé avant : le champ est déjà vidé)
    c.dataset.sdSigne = /[1-9]/.test(c.value) ? "fait" : "attente";
    dessin.allumer(ouvert, champActif);
    if (enFeuille() && estNumerique(c)) { monterLePave(); if (pave) pave.attacher(c); }
  }, { signal });

  // le clavier : Entrée ou Tab passe au champ suivant (puis au mot suivant), Maj+Tab revient, Échap ferme
  donnees.addEventListener("keydown", (ev) => {
    const t = ev.target;
    if (!t.closest || !t.closest("#sdr-editeur")) return;
    if (ev.key === "Escape") {
      ev.preventDefault();
      ev.stopPropagation();
      fermerMot({ valider: false });
      return;
    }
    const champ = t.matches("input[data-sd-champ]") ? t : null;
    if (t.matches("input[data-sd-cherche]")) {
      if (ev.key === "Enter") { ev.preventDefault(); ev.stopPropagation(); choisirSeuleLigne(t); }
      return;
    }
    if (ev.key === "Enter" && champ) {
      ev.preventDefault();
      ev.stopPropagation();       // (l'établi quitterait le champ : c'est le passage au suivant qui le fait)
      suivant(champ);
      return;
    }
    if (ev.key === "Tab" && !ev.altKey && !ev.ctrlKey && !ev.metaKey) {
      const sec = t.closest(".sdr-ed");
      const tous = [...sec.querySelectorAll("input:not(:disabled), button:not(:disabled):not([hidden]):not([tabindex='-1']), summary, select")]
        .filter((x) => visible(x));
      const i = tous.indexOf(t);
      if (!ev.shiftKey && i === tous.length - 1) {
        ev.preventDefault();
        const m = motSuivant(ouvert);
        if (m) ouvrirMot(m); else fermerMot({ valider: true });
      } else if (ev.shiftKey && i === 0) {
        ev.preventDefault();
        if (champ) precedent(champ);
        else { const m = motPrecedent(ouvert); if (m) ouvrirMot(m); }
      }
    }
  }, { capture: true, signal });

  // la frappe : l'écho sur le dessin, le signe du sens choisi, la recherche
  donnees.addEventListener("input", (ev) => {
    const t = ev.target;
    if (t.matches && t.matches("input[data-sd-cherche]")) { filtrer(t.closest(".sdr-ed")); return; }
    if (!t.matches || !t.matches("#sdr-editeur input[data-sd-champ]")) return;
    signerSelonSens(t);
    majSens(t);
    echo(t);
  }, { signal });

  // ------------------------------------------------------------------ le sens d'une composante (↓ ↑, ← →, ↺ ↻)
  // Deux boutons liés au champ signé et au même nombre : en choisir un retourne le signe du nombre ; un champ vide
  // prend le signe du sens allumé dès le premier chiffre (« 32,5 » avec ↓ allumé s'écrit −32,5).
  const champDuSens = (b) => {
    const sec = b.closest(".sdr-ed");
    return sec ? sec.querySelector(`input[data-sd-champ="${CSS.escape(b.dataset.sdPour || "")}"]`) : null;
  };
  const boutonsSens = (c) => {
    const sec = c.closest(".sdr-ed");
    return sec ? [...sec.querySelectorAll(`button[data-sd-sens][data-sd-pour="${CSS.escape(c.dataset.sdChamp)}"]`)] : [];
  };
  function sensAllume(c) {
    const b = boutonsSens(c).find((x) => x.getAttribute("aria-pressed") === "true");
    return b ? b.dataset.sdSens : "";
  }
  function choisirSens(b) {
    const c = champDuSens(b);
    boutonsSens(c || b).forEach((x) => x.setAttribute("aria-pressed", x === b ? "true" : "false"));
    if (!c) return;
    const v = c.value.trim();
    const voulu = b.dataset.sdSens;
    if (v && /[1-9]/.test(v)) {
      const negatif = v.startsWith("-");
      if ((voulu === "-") !== negatif) {
        c.value = negatif ? v.slice(1) : `-${v}`;
        c.dispatchEvent(new Event("input", { bubbles: true }));
      }
    } else if (!v && c.defaultValue && /[1-9]/.test(c.defaultValue)) {
      // rien de tapé : le nombre du moteur, retourné
      const d = c.defaultValue.trim(), negatif = d.startsWith("-");
      if ((voulu === "-") !== negatif) {
        c.value = negatif ? d.slice(1) : `-${d}`;
        c.dispatchEvent(new Event("input", { bubbles: true }));
      }
    }
    if (document.activeElement !== c) allerAuChamp(c);
  }
  // (data-sd-signe : « attente » tant que le champ n'a aucun chiffre non nul — vidé à l'entrée, ou « 0 » ; le premier
  //  chiffre non nul prend alors le signe du sens allumé ; « ± » le change ensuite à volonté)
  function signerSelonSens(c) {
    const v = c.value;
    if (!/[1-9]/.test(v)) { c.dataset.sdSigne = "attente"; return; }
    if (c.dataset.sdSigne !== "attente") return;
    c.dataset.sdSigne = "fait";
    if (sensAllume(c) === "-" && !v.startsWith("-")) {
      const p = c.selectionStart ?? v.length;
      c.value = `-${v}`;
      try { c.setSelectionRange(p + 1, p + 1); } catch (e) { /* champ sans sélection */ }
    }
  }
  function majSens(c) {
    const v = c.value.trim();
    if (!/[1-9]/.test(v)) return;
    const s = v.startsWith("-") ? "-" : "+";
    boutonsSens(c).forEach((x) => x.setAttribute("aria-pressed", x.dataset.sdSens === s ? "true" : "false"));
  }

  // ------------------------------------------------------------------ l'écho sur le dessin (la cote montre ce qu'on tape)
  // Un champ quitté sans changement (rien ne part, le dessin n'est pas refait) : sa cote reprend son texte droit.
  function effacerEcho(k) {
    stage.querySelectorAll(`[data-sd-echo="${CSS.escape(k)}"]`).forEach((t) => {
      if (t.dataset.sdEchoAvant === undefined) return;
      t.textContent = t.dataset.sdEchoAvant;
      t.classList.remove("sdr-echo");
      delete t.dataset.sdEchoAvant;
    });
  }
  donnees.addEventListener("focusout", (ev) => {
    const t = ev.target;
    if (!t.matches || !t.matches("#sdr-editeur input[data-sd-champ]")) return;
    // (après commun.viderAuFocus, qui rend au champ vidé sa valeur)
    queueMicrotask(() => { if (!fini() && t.isConnected && (t.value === t.defaultValue || !t.value.trim())) effacerEcho(t.dataset.sdChamp); });
  }, { signal });
  function echo(c) {
    const k = c.dataset.sdChamp;
    if (!k) return;
    stage.querySelectorAll(`[data-sd-echo="${CSS.escape(k)}"]`).forEach((t) => {
      if (t.dataset.sdEchoAvant === undefined) t.dataset.sdEchoAvant = t.textContent;
      const v = texteEcho(c.value);
      const modele = t.dataset.sdModele || "{}";
      t.textContent = v ? modele.replace("{}", v) : t.dataset.sdEchoAvant;
      t.classList.toggle("sdr-echo", !!v);
    });
  }

  // ------------------------------------------------------------------ la recherche du catalogue
  function filtrer(sec) {
    if (!sec) return;
    const q = sec.querySelector("input[data-sd-cherche]");
    const mots = normaliser(q ? q.value : "").split(" ").filter(Boolean);
    const familles = [...sec.querySelectorAll('button[data-sd-famille][aria-pressed="true"]:not([data-sd-ligne])')].map((b) => b.dataset.sdFamille);
    let n = 0;
    // (le NOM seul : « 88 » ne doit pas trouver « Plat 80×8 » par ses cotes écrites à côté)
    sec.querySelectorAll("[data-sd-ligne]").forEach((l) => {
      const t = normaliser(l.dataset.sdLigne);
      const ok = mots.every((m) => t.includes(m)) && (!familles.length || familles.includes(l.dataset.sdFamille));
      l.hidden = !ok;
      if (ok) n += 1;
    });
    sec.dataset.sdTrouve = String(n);
  }
  function filtrerTout() { donnees.querySelectorAll(".sdr-ed").forEach((s) => { if (s.querySelector("[data-sd-ligne]")) filtrer(s); }); }
  function choisirSeuleLigne(q) {
    const sec = q.closest(".sdr-ed");
    const lignes = [...sec.querySelectorAll("[data-sd-ligne]")].filter((l) => !l.hidden);
    if (lignes.length === 1) lignes[0].click();
    else if (!lignes.length) toast("Aucun profil ne correspond");
  }

  // ------------------------------------------------------------------ toucher un objet allume son mot ; une bulle le lie
  // (les classes sont reposées après chaque réponse : un bord touché renvoie aussitôt une phrase neuve)
  let minuterieFlash = 0, motFlash = "", motLie = "";
  function poserLiens() {
    donnees.querySelectorAll(".sdr-mot[data-sd-mot]").forEach((m) => {
      m.classList.toggle("sdr-flash", m.dataset.sdMot === motFlash);
      m.classList.toggle("sdr-lie", m.dataset.sdMot === motLie);
    });
  }
  function flash(mot) {
    if (!mot) return;
    motFlash = "";
    poserLiens();
    void donnees.offsetWidth;      // (l'animation repart)
    motFlash = mot;
    poserLiens();
    clearTimeout(minuterieFlash);
    minuterieFlash = setTimeout(() => { if (!fini()) { motFlash = ""; poserLiens(); } }, 1400);
  }
  function lier(mot) { motLie = mot || ""; poserLiens(); }
  signal.addEventListener("abort", () => clearTimeout(minuterieFlash), { once: true });

  // le dernier mot qui a eu le focus (rien d'autre ne l'a pris depuis)
  let motFocus = "";
  document.addEventListener("focusin", (ev) => {
    const m = ev.target.closest && ev.target.closest(".sdr-mot[data-sd-mot]");
    motFocus = m && donnees.contains(m) ? m.dataset.sdMot : "";
  }, { signal });

  // ------------------------------------------------------------------ hors de l'éditeur : il se ferme
  document.addEventListener("pointerdown", (ev) => {
    if (!ouvert) return;
    const t = ev.target;
    if (!t.closest) return;
    if (t.closest("#sdr-editeur, .sdr-pave, #sdr-phrase, #sdr-lequel, #toast, .aide-bulle")) return;
    // au doigt, la feuille couvre le bas : un toucher sur le dessin ferme l'éditeur (le champ quitté part)
    if (t.closest("#stage") && t.closest("[data-sd-mot], [data-sd-fiche], [data-sd-nom]")) return;
    fermerMot({ valider: true, garderFocus: true });
  }, { capture: true, signal });
  document.addEventListener("keydown", (ev) => {
    if (ev.key !== "Escape" || !ouvert) return;
    if (ev.target.closest && ev.target.closest("#sdr-editeur")) return;
    fermerMot({ valider: false });
  }, { signal });

  // ------------------------------------------------------------------ la mise en page suit la fenêtre
  const replacer = () => { if (!fini()) { const avant = bench.dataset.sdMode; placer(); if (avant !== bench.dataset.sdMode) { fermerLePave(); if (ouvert) donnerFocus(champActif); poserEtat(); } } };
  mqFeuille.addEventListener("change", replacer, { signal });
  addEventListener("resize", () => image(replacer), { signal });
  // la phrase peut changer de hauteur (une réponse, une rotation) : la bulle suit son mot
  const veillePhrase = new ResizeObserver(() => { if (ouvert && !fini()) placer(); });
  veillePhrase.observe(donnees);
  signal.addEventListener("abort", () => veillePhrase.disconnect(), { once: true });

  // ------------------------------------------------------------------ « Calcul… » : la carte grise l'ancien résultat
  const calcule = document.getElementById("calcule");
  if (calcule) {
    const veilleCalcul = new MutationObserver(() => {
      if (calcule.classList.contains("on")) bench.dataset.sdCalcul = ""; else delete bench.dataset.sdCalcul;
    });
    veilleCalcul.observe(calcule, { attributes: true, attributeFilter: ["class"] });
    signal.addEventListener("abort", () => veilleCalcul.disconnect(), { once: true });
  }

  // ------------------------------------------------------------------ la taille de la toile (le moteur dessine à ces px)
  // C'est la taille AU REPOS : une feuille ouverte (au doigt) rétrécit la toile le temps de la saisie, mais le dessin
  // qu'on renvoie pendant ce temps doit rester celui du repos — sinon, la feuille refermée, il resterait petit. Le
  // dessin se range alors au-dessus de la feuille par un recadrage (js/soudures_dessin.js), pas par un autre calcul.
  const mesurerToile = () => { const r = stage.getBoundingClientRect(); return { largeur: Math.round(r.width), hauteur: Math.round(r.height) }; };
  const auRepos = () => !(ouvert && enFeuille()) && bench.dataset.sdCarte !== "ouverte";
  let tailleRepos = null;
  function toile() {
    if (auRepos() || !tailleRepos) {
      const t = mesurerToile();
      if (!t.largeur || !t.hauteur) return t;
      tailleRepos = t;
    }
    tailleVue = tailleRepos;
    return tailleRepos;
  }
  // au repos, une toile qui change nettement de taille (rotation, colonne élargie) : le dessin est relu à la nouvelle
  const veilleToile = new ResizeObserver(() => {
    if (fini() || !auRepos() || typeof relire !== "function") return;
    const t = mesurerToile();
    if (!t.largeur || !t.hauteur) return;
    tailleRepos = t;
    if (!tailleVue) { tailleVue = t; return; }
    const ecart = Math.max(Math.abs(t.largeur - tailleVue.largeur) / tailleVue.largeur, Math.abs(t.hauteur - tailleVue.hauteur) / tailleVue.hauteur);
    if (ecart < ECART_RELIRE) return;
    clearTimeout(minuterieToile);
    // (relire refait la requête : la taille reçue par le dessin devient tailleVue, par toile()). La première fois — la
    // phrase et la carte viennent de prendre leur place —, tout de suite : un toucher posé juste après le premier
    // dessin ne doit pas tomber sur un dessin qu'on remplace. Ensuite, après 250 ms de calme (une rotation s'anime).
    if (!premierRelu && !ouvert) { premierRelu = true; relire(); return; }
    minuterieToile = setTimeout(() => { if (!fini() && auRepos() && !ouvert) relire(); }, 250);
  });
  let minuterieToile = 0, premierRelu = false;
  veilleToile.observe(stage);
  signal.addEventListener("abort", () => { veilleToile.disconnect(); clearTimeout(minuterieToile); }, { once: true });

  // le premier rendu (la phrase peut être déjà là quand on monte)
  apresDonnees();
  signal.addEventListener("abort", () => {
    fermerLePave();
    zonePave.remove();
    styleOuvert.remove();
    ["sdOuvert", "sdChamp", "sdMode", "sdPave", "sdCarte", "sdCalcul"].forEach((k) => delete bench.dataset[k]);
    ["--sdr-ed-x", "--sdr-ed-y", "--sdr-ed-hmax", "--sdr-feuille-h", "--sdr-zone-h"].forEach((p) => bench.style.removeProperty(p));
  }, { once: true });

  return {
    toile,
    ouvrirMot: (mot, champ) => ouvrirMot(mot, champ),
    fermer: () => fermerMot({ valider: true }),
    // (pour le harnais) l'état d'affichage
    etat: () => ({ ouvert, champ: champActif, mode: bench.dataset.sdMode }),
  };
}
