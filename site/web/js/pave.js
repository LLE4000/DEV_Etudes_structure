// LE PAVÉ NUMÉRIQUE DU SITE : la saisie des nombres au doigt. UN seul pavé, partagé par les éditeurs de mots des
// Soudures et l'éditeur de Section quelconque (R2 : une source). Il existe parce que le pavé décimal du téléphone n'a
// pas de « − » (iOS) : un champ signé prenait jusqu'ici le clavier entier (js/plan.js, les cotes « signe »).
//
// Seize touches : 0 à 9, « , » (la décimale), « ± », « ⌫ », « Suivant › », « Annuler », « OK ». Ce fichier ne fait QUE
// le pavé : l'écran choisit la feuille qui le porte, ses champs, leur titre, leurs bornes. Aucun nombre n'est calculé
// ici (le moteur Python calcule) : le pavé écrit du TEXTE dans un vrai <input>, comme un clavier.
//
// L'API
//   monterPave(conteneur, { champ, surSuivant, surValider, surAnnuler, suivant }) → { attacher, detacher, fermer, element }
//     conteneur      l'élément de l'écran où le pavé s'ajoute (au téléphone : une feuille montante).
//     champ()        rend le champ courant (un HTMLInputElement). Lu au montage, après chaque « Suivant › », et quand le
//                    champ attaché a quitté la page (l'écran l'a redessiné). Facultatif : attacher() suffit.
//     surSuivant(champ), surValider(champ), surAnnuler(champ)
//                    appelés APRÈS l'effet de la touche sur le champ (« Suivant › », « OK », « Annuler »).
//     suivant        true | false | (champ) => booléen : la touche « Suivant › » se montre. Relu à chaque attache (le
//                    dernier champ d'une chaîne la cache : « OK » prend alors deux rangées). Par défaut : s'il y a surSuivant.
//   attacher(champ)  le pavé tape dans ce champ. Il lui pose inputmode="none" (le clavier du système ne s'ouvre pas) et
//                    lui donne le focus. À appeler AVANT de le focaliser : un pointerdown de l'écran, pas un focus.
//   detacher()       rend au champ son inputmode d'avant ; le pavé reste affiché.
//   fermer()         détache, retire le pavé, annonce une hauteur nulle. Sans effet la deuxième fois.
//   element          la racine du pavé (div.pave) ; l'écran peut y griser une touche (disabled : « OK » hors des bornes).
//   Un champ numérique (inputmode decimal ou numeric) DU CONTENEUR, touché ou focalisé, prend le pavé de lui-même.
//   « Annuler » rend au champ son texte d'avant (celui de l'attache, ou du dernier « change ») ; « ⌫ » tenu efface en
//   répétant. Entrée, Tab et Échap du clavier physique restent à l'écran : chacun a sa chaîne.
//
// Ce que le pavé émet
//   « input » (bubbles) sur le champ, à chaque touche qui change son texte ;
//   « change » (bubbles) sur le champ, à « OK » et « Suivant › », si son texte a changé depuis l'attache (comme un
//     champ natif : rien de tapé, rien d'envoyé) ;
//   « keydown » Backspace sur le champ, quand « ⌫ » le trouve vide (comme le clavier : un champ « vide = automatique »
//     se vide exprès, commun.viderAuFocus) ;
//   « pave:taille » (bubbles, detail.hauteur en px) sur le conteneur, quand la hauteur du pavé change (0 à la fermeture) ;
//   --pave-hauteur sur :root (la hauteur en px), retirée quand plus aucun pavé n'est monté : l'écran recadre son
//     dessin AU-DESSUS (la cote éditée n'est jamais couverte).
//
// Les attributs (stables, pour le harnais)
//   div.pave[role=group][aria-label="Pavé numérique"][data-suivant="oui|non"] > div.pave-grille > seize touches ;
//   chaque touche : button[type=button][data-touche="0".."9"|","|"±"|"⌫"|"suivant"|"annuler"|"ok"][aria-label],
//     hors de l'ordre de tabulation (tabindex=-1 : au clavier physique, on tape dans le champ) ; appuyée : [data-appui] ;
//   le champ attaché : inputmode="none" (rendu au détachement : le HTML garde inputmode="decimal").
//
// Le texte du champ
//   « - » (le trait d'union) en tête au plus, des chiffres, une virgule au plus : ce que lisent commun.valeurSaisie et
//   commun.lire_nombre du moteur (le « − » typographique, lui, ne se lit pas). Jamais « −0 » : un signe devant un zéro
//   seul attend son chiffre (« - »). « ± » change le signe du NOMBRE, où que soit le curseur. Un « . » tapé au clavier
//   physique devient « , », un « - » change le signe ; le reste du clavier physique tape normalement. À « OK » et
//   « Suivant › », le texte est conclu (finir) : « 12, » → « 12 », « -0,0 » → « 0,0 », « - » → « ».
//
// Les fonctions PURES (jouées par node : tests/test_pave_js.py)
//   taper(texte, touche, curseur, fin) → { texte, curseur, fin } : une touche d'édition (chiffre, « , » ou « . », « ± »,
//     « ⌫ ») sur le texte et sa sélection [curseur, fin) ; une autre touche ne change rien.
//   finir(texte) → le texte conclu.
//
// Aucun effet à l'import : la feuille de style (css/pave.css) se pose au premier montage, une fois ; elle se réactive si
// app.js l'a désactivée en quittant la page (il désactive, sans les retirer, les feuilles qu'une page n'annonce pas).

// les seize touches, dans l'ordre de lecture du pavé (rangée par rangée) ; « zone » nomme sa case dans css/pave.css
export const TOUCHES = [
  { touche: "7", zone: "c7" }, { touche: "8", zone: "c8" }, { touche: "9", zone: "c9" },
  { touche: "⌫", zone: "eff", nom: "Effacer", sorte: "fonction" },
  { touche: "4", zone: "c4" }, { touche: "5", zone: "c5" }, { touche: "6", zone: "c6" },
  { touche: "annuler", zone: "ann", nom: "Annuler", texte: "Annuler", sorte: "annuler" },
  { touche: "1", zone: "c1" }, { touche: "2", zone: "c2" }, { touche: "3", zone: "c3" },
  { touche: "suivant", zone: "sui", nom: "Suivant", texte: "Suivant ›", sorte: "suivant" },
  { touche: "±", zone: "sig", nom: "Changer le signe", sorte: "fonction" },
  { touche: "0", zone: "c0" },
  { touche: ",", zone: "vir", nom: "Virgule", sorte: "fonction" },
  { touche: "ok", zone: "ok", nom: "OK", texte: "OK", sorte: "ok" },
];
const EFFACER_SVG = '<svg width="24" height="24" viewBox="0 0 24 24" aria-hidden="true" focusable="false">'
  + '<path d="M9 5h10a2 2 0 0 1 2 2v10a2 2 0 0 1-2 2H9l-6-7z"/><path d="M12.5 9.5l5 5M17.5 9.5l-5 5"/></svg>';
// la feuille du pavé, à côté de ce fichier (juste quelle que soit l'adresse de la page)
const FEUILLE = new URL("../css/pave.css", import.meta.url).href;
const ATTENTE_FEUILLE_MS = 1500;   // la feuille tarde ou manque : le pavé se montre quand même
const APPUI_MS = 90;               // une touche brève reste appuyée à l'œil au moins ce temps
const REPETE_APRES_MS = 450;       // « ⌫ » tenu : il efface après ce temps…
const REPETE_MS = 70;              // … puis à ce rythme
const NUMERIQUE = 'input[inputmode="decimal"], input[inputmode="numeric"]';

// ------------------------------------------------------------------ le texte (fonctions PURES)
// Le texte ramené à sa forme : « - » en tête au plus, des chiffres, une virgule au plus. Les espaces (milliers) tombent,
// « . » se lit « , », « − » et « – » se lisent « - » ; une virgule sans chiffre devant en reçoit un (« ,5 » → « 0,5 ») ;
// les zéros de tête tombent (« 05 » → « 5 ») ; « -0 » devient « - ». Les positions a et b (curseur et fin de la sélection)
// suivent le texte.
function former(texte, a, b) {
  const s = String(texte ?? "");
  let t = "", x = 0, y = 0, virgule = false;
  for (let i = 0; i <= s.length; i++) {
    if (i === a) x = t.length;
    if (i === b) y = t.length;
    if (i === s.length) break;
    let c = s[i];
    if (c === ".") c = ",";
    else if (c === "−" || c === "–") c = "-";
    if (c >= "0" && c <= "9") t += c;
    else if (c === "," && !virgule) { t += c; virgule = true; }
    else if (c === "-" && t === "") t = "-";
  }
  const s0 = t.startsWith("-") ? 1 : 0;
  // la virgule de tête reçoit son zéro (un curseur posé juste avant elle reste avant le zéro)
  if (t[s0] === ",") {
    t = t.slice(0, s0) + "0" + t.slice(s0);
    if (x > s0) x += 1;
    if (y > s0) y += 1;
  }
  // les zéros de tête de la partie entière
  while (t[s0] === "0" && t[s0 + 1] >= "0" && t[s0 + 1] <= "9") {
    t = t.slice(0, s0) + t.slice(s0 + 1);
    if (x > s0) x -= 1;
    if (y > s0) y -= 1;
  }
  // jamais « −0 » : le signe attend son chiffre
  if (t === "-0") { t = "-"; x = Math.min(x, 1); y = Math.min(y, 1); }
  return { texte: t, curseur: x, fin: y };
}

// Une touche d'édition sur le texte et sa sélection [curseur, fin) ; rend le texte et la nouvelle sélection. Sans
// curseur : la fin du texte. Un chiffre ou la virgule remplace la sélection (jamais avant le signe) ; une seconde virgule
// ne fait rien ; « ⌫ » efface la sélection ou le caractère avant le curseur ; « ± » change le signe du nombre, où que soit
// le curseur (la sélection suit ses chiffres : « 150 » tout sélectionné, « ± » puis « 7 » donne « -7 »).
export function taper(texte, touche, curseur, fin) {
  const brut = String(texte ?? "");
  const borne = (v, d) => (Number.isInteger(v) ? Math.min(Math.max(v, 0), brut.length) : d);
  let a = borne(curseur, brut.length), b = borne(fin, a);
  if (b < a) [a, b] = [b, a];
  const rien = { texte: brut, curseur: a, fin: b };
  const k = touche === "." ? "," : String(touche);
  let { texte: t, curseur: x, fin: y } = former(brut, a, b);
  const s0 = t.startsWith("-") ? 1 : 0;
  if (x === y && x < s0 && (/^\d$/.test(k) || k === ",")) x = y = s0;
  if (/^\d$/.test(k)) {
    t = t.slice(0, x) + k + t.slice(y);
    x = y = x + 1;
  } else if (k === ",") {
    if ((t.slice(0, x) + t.slice(y)).includes(",")) return rien;
    t = t.slice(0, x) + "," + t.slice(y);
    x = y = x + 1;
  } else if (k === "⌫") {
    if (x !== y) { t = t.slice(0, x) + t.slice(y); y = x; }
    else if (x > 0) { t = t.slice(0, x - 1) + t.slice(x); x = y = x - 1; }
    else return rien;
  } else if (k === "±") {
    if (s0) { t = t.slice(1); x = Math.max(0, x - 1); y = Math.max(0, y - 1); }
    else { t = "-" + t; x += 1; y += 1; }
  } else return rien;
  return former(t, x, y);
}

// Le texte CONCLU, celui qui part : sans virgule finale, sans signe seul, jamais un zéro négatif.
export function finir(texte) {
  let t = former(texte, 0, 0).texte;
  if (t.endsWith(",")) t = t.slice(0, -1);
  if (t === "-") t = "";
  if (/^-0(,0*)?$/.test(t)) t = t.slice(1);
  return t;
}

// ------------------------------------------------------------------ la feuille de style (posée au premier emploi)
const chargements = new WeakMap();   // lien → { promesse, echec } : la fin de son chargement
function suivreChargement(l) {
  let s = chargements.get(l);
  if (!s) {
    s = { echec: false };
    s.promesse = new Promise((ok) => {
      l.addEventListener("load", () => ok(), { once: true });
      l.addEventListener("error", () => { s.echec = true; ok(); }, { once: true });
    });
    chargements.set(l, s);
  }
  return s.promesse;
}
function poserFeuille() {
  let l = [...document.querySelectorAll('link[rel~="stylesheet"]')].find((x) => x.href === FEUILLE);
  // notre lien dont le chargement a échoué (réseau coupé) : un neuf. Un lien qu'on n'a pas posé n'est jamais retiré.
  if (l && !l.sheet && chargements.has(l) && chargements.get(l).echec) { l.remove(); l = null; }
  if (!l) {
    l = document.createElement("link");
    l.rel = "stylesheet";
    suivreChargement(l);
    l.href = FEUILLE;
    document.head.append(l);
  }
  // (app.js désactive en partant les feuilles que la page suivante n'annonce pas : la nôtre revient avec le pavé)
  if (l.media === "not all") l.removeAttribute("media");
  if (l.sheet && l.sheet.disabled) l.sheet.disabled = false;
  return l.sheet ? Promise.resolve() : suivreChargement(l);
}

// ------------------------------------------------------------------ la hauteur annoncée (tous les pavés montés)
const hauteurs = new Map();          // racine d'un pavé monté → sa hauteur (px)
function publierHauteur() {
  const r = document.documentElement.style;
  if (hauteurs.size) r.setProperty("--pave-hauteur", `${Math.max(...hauteurs.values())}px`);
  else r.removeProperty("--pave-hauteur");
}

// ------------------------------------------------------------------ le pavé
export function monterPave(conteneur, options = {}) {
  const o = options || {};
  const arret = new AbortController();
  const { signal } = arret;
  const el = document.createElement("div");
  el.className = "pave";
  el.setAttribute("role", "group");
  el.setAttribute("aria-label", "Pavé numérique");
  el.innerHTML = '<div class="pave-grille">' + TOUCHES.map((d) => `<button type="button" tabindex="-1"`
    + ` class="pave-t pave-${d.sorte || "chiffre"} pave-${d.zone}" data-touche="${d.touche}" aria-label="${d.nom || d.touche}">`
    + `${d.touche === "⌫" ? EFFACER_SVG : (d.texte || d.touche)}</button>`).join("") + "</div>";
  const touche = (k) => el.querySelector(`[data-touche="${k}"]`);
  // caché jusqu'à ce que sa feuille soit là : jamais seize boutons bruts à l'écran
  el.style.display = "none";
  conteneur.append(el);
  const montrer = () => { if (!signal.aborted) el.style.removeProperty("display"); };
  poserFeuille().then(montrer);
  const secours = setTimeout(montrer, ATTENTE_FEUILLE_MS);
  signal.addEventListener("abort", () => clearTimeout(secours), { once: true });

  // ---- la hauteur : annoncée à l'écran à chaque changement (rangées compactes, feuille cachée, fermeture)
  let derniere = -1;
  function annoncer(h) {
    if (h === derniere) return;
    derniere = h;
    if (h > 0) hauteurs.set(el, h); else hauteurs.delete(el);
    publierHauteur();
    conteneur.dispatchEvent(new CustomEvent("pave:taille", { bubbles: true, detail: { hauteur: h } }));
  }
  const taille = new ResizeObserver(() => { if (!signal.aborted) annoncer(el.offsetHeight); });
  taille.observe(el);
  signal.addEventListener("abort", () => taille.disconnect(), { once: true });

  // ---- le champ attaché
  let attache = null;        // le champ qui reçoit les touches
  let arretChamp = null;     // ses écouteurs
  let modeAvant = null;      // son inputmode d'avant (null : il n'en avait pas)
  let valeurAvant = "";      // son texte à l'attache (« Annuler » le rend), puis à chaque « change »
  let modifie = false;       // tapé depuis l'attache, au pavé ou au clavier physique

  const montrerSuivant = (c) => (typeof o.suivant === "function" ? !!o.suivant(c) : o.suivant === undefined ? !!o.surSuivant : !!o.suivant);
  function majSuivant(c) {
    const oui = montrerSuivant(c);
    el.dataset.suivant = oui ? "oui" : "non";
    touche("suivant").hidden = !oui;
  }
  majSuivant(null);

  function donnerFocus(c) { if (document.activeElement !== c) c.focus({ preventScroll: true }); }
  function selection(c) {
    const n = c.value.length;
    return [c.selectionStart ?? n, c.selectionEnd ?? c.selectionStart ?? n];
  }
  function poserSelection(c, a, b) { try { c.setSelectionRange(a, b); } catch (e) { /* un champ sans sélection */ } }
  const emettre = (c, type) => c.dispatchEvent(new Event(type, { bubbles: true }));

  function attacherChamp(c, focus) {
    if (!c || signal.aborted) return;
    if (c !== attache) {
      detacherChamp();
      attache = c;
      modeAvant = c.getAttribute("inputmode");
      c.setAttribute("inputmode", "none");
      // un champ déjà focalisé et vidé à l'entrée (commun.viderAuFocus) : sa valeur est celle du moteur
      valeurAvant = document.activeElement === c && c.value === "" && c.defaultValue !== "" ? c.defaultValue : c.value;
      modifie = false;
      arretChamp = new AbortController();
      c.addEventListener("keydown", clavier, { signal: arretChamp.signal });
      c.addEventListener("input", (ev) => { if (ev.isTrusted) modifie = true; }, { signal: arretChamp.signal });
      majSuivant(c);
    }
    if (focus) donnerFocus(c);
  }
  function detacherChamp() {
    if (!attache) return;
    arretChamp.abort();
    if (modeAvant === null) attache.removeAttribute("inputmode"); else attache.setAttribute("inputmode", modeAvant);
    attache = null;
    arretChamp = null;
    modifie = false;
  }
  // le champ qui reçoit la touche : l'attaché, s'il est encore dans la page ; sinon celui que l'écran désigne
  function cible() {
    if (attache && attache.isConnected) return attache;
    const c = o.champ ? o.champ() : null;
    if (c && c.isConnected) attacherChamp(c, false);
    return attache && attache.isConnected ? attache : null;
  }

  // ---- les touches
  function editer(k) {
    const c = cible();
    if (!c || c.disabled || c.readOnly) return false;
    donnerFocus(c);                      // d'abord : un champ qui se vide à l'entrée se vide avant la frappe
    // « ⌫ » sur un champ vide le dit au champ comme le clavier (un keydown « Backspace ») : un champ « vide = automatique »
    // vidé à l'entrée se vide alors EXPRÈS (commun.viderAuFocus) au lieu de reprendre sa valeur en sortant
    if (k === "⌫" && c.value === "") c.dispatchEvent(new KeyboardEvent("keydown", { key: "Backspace", bubbles: true }));
    const [a, b] = selection(c);
    const r = taper(c.value, k, a, b);
    if (r.texte === c.value) { poserSelection(c, r.curseur, r.fin); return false; }
    c.value = r.texte;
    poserSelection(c, r.curseur, r.fin);
    modifie = true;
    emettre(c, "input");
    return true;
  }
  function conclure(k) {
    const c = cible();
    if (c && modifie) {
      const t = finir(c.value);
      if (t !== c.value) { c.value = t; poserSelection(c, t.length, t.length); emettre(c, "input"); }
      if (c.value !== valeurAvant) emettre(c, "change");
      valeurAvant = c.value;
      modifie = false;
    }
    if (k === "ok") { if (o.surValider) o.surValider(c); return; }
    if (o.surSuivant) o.surSuivant(c);
    const n = o.champ ? o.champ() : null;   // l'écran a pu passer au champ suivant
    if (n && n !== attache && n.isConnected) attacherChamp(n, true);
  }
  function annuler() {
    const c = cible();
    if (c && c.value !== valeurAvant) { c.value = valeurAvant; poserSelection(c, c.value.length, c.value.length); emettre(c, "input"); }
    modifie = false;
    if (o.surAnnuler) o.surAnnuler(c);
  }
  function jouer(k) {
    if (signal.aborted) return false;
    if (k === "ok" || k === "suivant") { conclure(k); return true; }
    if (k === "annuler") { annuler(); return true; }
    return editer(k);
  }
  // le clavier physique tape dans le champ : seuls « . » (→ « , ») et « - » (→ « ± ») passent par le pavé
  function clavier(ev) {
    if (ev.ctrlKey || ev.metaKey || ev.altKey || ev.isComposing) return;
    const k = ev.key === "." || ev.key === "," || ev.key === "Decimal" ? "," : ev.key === "-" || ev.key === "Subtract" ? "±" : null;
    if (!k) return;
    ev.preventDefault();
    editer(k);
  }

  // ---- le doigt et la souris : le focus RESTE dans le champ (pointerdown empêché) ; la touche joue au clic, qui ne vient
  // que si le doigt lâche sur elle (glisser hors d'une touche l'annule), et qui vient aussi d'un lecteur d'écran
  let appuyee = null, depuis = 0, minuterie = 0, repetee = false;
  function relacher() {
    clearTimeout(minuterie);
    if (!appuyee) return;
    const b = appuyee;
    appuyee = null;
    setTimeout(() => { if (b !== appuyee) delete b.dataset.appui; }, Math.max(0, APPUI_MS - (performance.now() - depuis)));
  }
  function repeter(delai) {
    minuterie = setTimeout(() => {
      if (!appuyee || appuyee.dataset.touche !== "⌫") return;
      repetee = true;
      if (editer("⌫")) repeter(REPETE_MS);
    }, delai);
  }
  el.addEventListener("pointerdown", (ev) => {
    const b = ev.target.closest("button[data-touche]");
    if (!b) return;
    ev.preventDefault();
    if (ev.button !== 0 || b.disabled) return;
    relacher();
    repetee = false;
    appuyee = b;
    depuis = performance.now();
    b.dataset.appui = "";
    if (b.dataset.touche === "⌫") repeter(REPETE_APRES_MS);
  }, { signal });
  el.addEventListener("pointerup", relacher, { signal });
  el.addEventListener("pointercancel", relacher, { signal });
  el.addEventListener("pointerleave", relacher, { signal });
  el.addEventListener("contextmenu", (ev) => ev.preventDefault(), { signal });
  el.addEventListener("click", (ev) => {
    const b = ev.target.closest("button[data-touche]");
    if (!b || b.disabled || b.hidden) return;
    if (repetee && b.dataset.touche === "⌫") { repetee = false; return; }   // « ⌫ » tenu a déjà effacé
    jouer(b.dataset.touche);
  }, { signal });
  signal.addEventListener("abort", () => clearTimeout(minuterie), { once: true });

  // un champ numérique du conteneur, touché (avant son focus : le clavier du système ne s'ouvre pas) ou focalisé
  const champDuConteneur = (ev) => {
    const c = ev.target && ev.target.closest ? ev.target.closest(NUMERIQUE) : null;
    return c && c !== attache && !el.contains(c) ? c : null;
  };
  conteneur.addEventListener("pointerdown", (ev) => attacherChamp(champDuConteneur(ev), false), { capture: true, signal });
  conteneur.addEventListener("focusin", (ev) => attacherChamp(champDuConteneur(ev), false), { signal });

  function fermer() {
    if (signal.aborted) return;
    detacherChamp();
    annoncer(0);
    arret.abort();
    el.remove();
  }
  if (o.champ) attacherChamp(o.champ(), true);
  return {
    attacher: (c) => attacherChamp(c, true),
    detacher: detacherChamp,
    fermer,
    element: el,
  };
}
