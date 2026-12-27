// Ce que toutes les pages partagent : le thème (clair, sombre), le volet des modules, les messages éphémères, le
// bandeau du démarrage du moteur et l'état « lecture seule » des contrôles (lot S4), le manifeste du moteur.
//
// cablerRail n'est appelé qu'UNE fois, par js/app.js (l'application) : le rail survit aux écrans qui se succèdent ; câblé
// deux fois, le thème basculait deux fois (donc pas du tout).
export function cablerRail() {
  const racine = document.documentElement;
  document.addEventListener("click", (ev) => {
    const t = ev.target.closest("[data-theme-toggle]");
    if (t) {
      const sombre = racine.dataset.theme === "dark" || (!racine.dataset.theme && matchMedia("(prefers-color-scheme: dark)").matches);
      poserTheme(sombre ? "light" : "dark");
      return;
    }
    const m = ev.target.closest("[data-modules]");
    if (m) { document.body.classList.toggle("show-modules"); return; }
    if (!ev.target.closest(".modpanel")) document.body.classList.remove("show-modules");
  });
}

// Le THÈME (une source : le bouton du rail, l'en-tête du téléphone et la page « Paramètres » le posent ici) : « light »,
// « dark », ou « » — celui de l'appareil (la clé retirée : js/theme.js n'impose rien). themeChoisi() le relit.
export function poserTheme(choix) {
  const racine = document.documentElement;
  if (choix === "light" || choix === "dark") racine.dataset.theme = choix;
  else delete racine.dataset.theme;
  try {
    if (choix === "light" || choix === "dark") localStorage.setItem("stab.theme", choix);
    else localStorage.removeItem("stab.theme");
  } catch (e) { /* navigation privée : le thème vaut pour cette page */ }
}
export function themeChoisi() {
  const t = document.documentElement.dataset.theme;
  return t === "light" || t === "dark" ? t : "";
}

// LA VALEUR D'UNE SAISIE — un champ, un menu, une case que le moteur a écrits (api_web/commun.py : data-chemin,
// data-sorte, data-min, data-max) — telle qu'elle part au moteur. Une source : js/etabli.js (les notes) et
// js/ecran_parametres.js (le gabarit du bureau) la lisent. Un nombre illisible ou hors de ses bornes : { ok: false,
// pourquoi } — « un nombre est attendu », « entre 0,05 et 60 », « 0 au moins », « 60 au plus » : le refus se dit avec sa
// raison (``motRefus`` ; « Valeur refusée : « 80 » » ne disait pas la borne — les barres en acier, 14/11/2026).
// Le signe moins « − » que le site ÉCRIT (api_web/commun.py : fr, nb, saisie) se lit comme le trait d'union : un nombre
// copié d'un texte et collé dans un champ (« −0,875 ») part au moteur, qui le lit aussi (commun.lire_nombre ; lot DH,
// étape 4) — la valeur qu'un champ écrit lui-même garde « - ».
export function valeurSaisie(el) {
  if (el.type === "checkbox") return { ok: true, valeur: el.checked };
  if (el.dataset.sorte === "nombre" || el.dataset.sorte === "entier") {
    const t = el.value.replace(/[\s\u00a0\u202f]/g, "").replace(",", ".").replace(/^\u2212/, "-");
    const x = Number(t);
    const fr = (n) => String(+n).replace(".", ",");
    const min = el.dataset.min !== undefined ? el.dataset.min : null, max = el.dataset.max !== undefined ? el.dataset.max : null;
    if (t === "" || !Number.isFinite(x)) return { ok: false, valeur: el.value, pourquoi: "un nombre est attendu" };
    if (el.dataset.sorte === "entier" && !Number.isInteger(x)) return { ok: false, valeur: el.value, pourquoi: "un nombre entier est attendu" };
    if ((min !== null && x < +min) || (max !== null && x > +max)) {
      return { ok: false, valeur: el.value, pourquoi: min !== null && max !== null ? `entre ${fr(min)} et ${fr(max)}` : min !== null ? `${fr(min)} au moins` : `${fr(max)} au plus` };
    }
  }
  return { ok: true, valeur: el.value };
}
// ce qu'on dit d'une saisie refusée par la page : la valeur tapée, puis sa raison
export function motRefus(el, v) {
  return `Valeur refusée : « ${el.value} »${v && v.pourquoi ? ` — ${v.pourquoi}` : ""}`;
}
// un SEGMENT part s'il n'est pas déjà choisi ; une PUCE à bascule (data-bascule : les espacements admis des dalles)
// part toujours — allumée, elle s'éteint
export function segmentAEnvoyer(b) {
  return !b.classList.contains("on") || !!b.dataset.bascule;
}
// (13/11/2026, le propriétaire : « si je clique sur un 0, je dois l'effacer — je préfère que la case soit vide ») un champ
// NUMÉRIQUE de ``racine`` se VIDE quand on y entre : sa valeur reste écrite en gris (l'indication), on tape directement la
// nouvelle ; quitté sans rien taper, il reprend sa valeur et rien n'est envoyé. L'écouteur de sortie passe AVANT celui qui
// valide (phase de capture) ; une saisie en cours reprise après un calcul n'est pas touchée. Une source : les notes
// (js/etabli.js) et la page « Paramètres ».
// (lot B, garde-corps H) un champ numérique « VIDE = AUTOMATIQUE » (data-vide : commun.num(..., auto=…), envoyé en texte)
// se vide AUSSI en y entrant, et reprend sa valeur si on le quitte sans rien taper. Pour le vider EXPRÈS (sa valeur
// automatique, par défaut) : on EFFACE — Retour arrière ou Suppr dans le champ vidé, ou ce qu'on avait tapé ; son texte
// indicatif revient (« 1 100 par défaut ») et le champ part vide.
export const NUMERIQUE = 'input[data-sorte="nombre"]:not([readonly]):not(:disabled), input[data-sorte="entier"]:not([readonly]):not(:disabled), '
  + 'input[data-sorte="texte"][data-vide]:not([readonly]):not(:disabled)';
export function viderAuFocus(racine, { signal } = {}) {
  racine.addEventListener("focusin", (ev) => {
    const el = ev.target.closest(NUMERIQUE);
    if (!el || el.dataset.indication !== undefined || el.defaultValue === "") return;
    if (el.value !== el.defaultValue && el.value !== "") return;
    el.dataset.indication = el.placeholder;
    el.placeholder = el.defaultValue;
    el.value = "";
  }, { signal });
  // le vide VOULU d'un champ « vide = automatique » : marqué (data-vider), son texte indicatif revient
  const videVoulu = (el) => {
    if (el.dataset.vide === undefined || el.dataset.indication === undefined || el.value !== "") return;
    el.dataset.vider = "1";
    el.placeholder = el.dataset.indication;
  };
  racine.addEventListener("keydown", (ev) => {
    const el = (ev.key === "Backspace" || ev.key === "Delete") && ev.target.closest(NUMERIQUE);
    if (el) videVoulu(el);
  }, { signal });
  racine.addEventListener("input", (ev) => {
    const el = ev.target.closest(NUMERIQUE);
    if (!el) return;
    if (el.value === "") videVoulu(el);
    else delete el.dataset.vider;
  }, { signal });
  racine.addEventListener("focusout", (ev) => {
    const el = ev.target.closest(NUMERIQUE);
    if (!el || el.dataset.indication === undefined) return;
    if (el.value.trim() === "" && el.dataset.vider === undefined) el.value = el.defaultValue;
    el.placeholder = el.dataset.indication;
    delete el.dataset.indication;
    delete el.dataset.vider;
  }, { capture: true, signal });
}

// L'entrée « bientôt » de la barre (Paramètres) : elle viendra avec les comptes du bureau ; d'ici là, un clic le dit.
// Chaque écran du bureau (l'accueil, les projets, l'équipe) la câble avec le signal de son montage.
export function cablerBientot(signal) {
  document.addEventListener("click", (ev) => {
    const b = ev.target.closest("[data-bientot]");
    if (b) { ev.preventDefault(); toast("Bientôt : avec les comptes du bureau."); }
  }, { signal });
}

let minuterie = null;
// le dernier message DIT : on ne relit jamais l'écran (js/lignes.js peut y lier un nombre à son unité par une insécable)
let dit = "";
// les messages RETENUS pendant la fermeture d'un écran (js/app.js, C1) : le champ qui perd le focus à la fermeture peut
// dire « Valeur refusée » dans un corps qui va être remplacé ; app.js les retient, puis les rend à l'écran suivant
let retenus = null;
export function retenirToasts() { retenus = []; }
export function lacherToasts() { const r = retenus || []; retenus = null; return r; }
// Un refus écrit ses symboles comme l'écran : « N_Ed est l'effort de compression… » s'y lisait avec son tiret bas. COPIE NOMMÉE de
// api_web/commun._SYMBOLE (tests/test_site_js.py les lie) ; « esc » passe d'abord, rien de tapé ne devient une balise.
const SYMBOLE = /([A-Za-zΑ-Ωα-ωϐϑϕϖϰϱϵØøℓ][\u0300-\u036f]*(?:&#39;|′)?)_([A-Za-z0-9éèàùêçΑ-Ωα-ωϐϑϕϖϰϱϵØø⊥∥]+(?:,[A-Za-z0-9éèàùêçΑ-Ωα-ωϐϑϕϖϰϱϵØø⊥∥]+)*)/g;
// (27/12/2026) ce qu'un refus CITE entre guillemets est ce que l'utilisateur a tapé (« Date illisible « P_12 » ») : tel quel, sans
// indice — api_web/commun.refus_html est la même règle, le même test les lie
export const phrase = (t) => esc(t).split(/(«[^«»]*»)/).map((m, i) => (i % 2 ? m : m.replace(SYMBOLE, "$1<sub>$2</sub>"))).join("");
// (duree_ms : un message qui doit rester plus longtemps à l'écran — l'échec d'un plan PDF, que l'on doit pouvoir lire en
//  entier et rapporter ; sans elle, 2,6 s, et 7 s pour une erreur. Infinity : un message TENU, qui ne s'efface pas seul —
//  l'attente d'un plan PDF, jusqu'au message suivant ; son écran le retire s'il se ferme avant : retirerToast)
export function toast(texte, erreur = false, duree_ms = 0) {
  if (retenus) { retenus.push([texte, !!erreur]); return; }
  const t = document.getElementById("toast");
  if (!t) { if (erreur) alert(texte); return; }
  dit = texte;
  t.innerHTML = phrase(texte);
  t.classList.toggle("erreur", !!erreur);
  t.hidden = false;
  clearTimeout(minuterie);
  minuterie = duree_ms === Infinity ? null : setTimeout(() => { t.hidden = true; }, duree_ms > 0 ? duree_ms : (erreur ? 7000 : 2600));
}
// un message tenu s'en va — s'il est encore celui qu'on voit (un autre l'a peut-être remplacé depuis)
export function retirerToast(texte) {
  const t = document.getElementById("toast");
  if (!t || t.hidden || !texte || dit !== texte) return;
  clearTimeout(minuterie);
  t.hidden = true;
}

export function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

// ------------------------------------------------------------------ fichiers à télécharger
// Un nom de fichier sûr, quel qu'il vienne (le moteur, un nom de note) : le dernier morceau d'un chemin (ni « / » ni
// « \ »), sans « .. », sans caractère que Windows refuse ni caractère INVISIBLE (contrôle, mise en forme — l'inversion
// du sens d'écriture U+202E fait lire un « .json » comme un « .exe » —, séparateur de ligne), sans point ni espace aux
// bouts ; l'extension survit à la coupe d'un nom trop long ; « fichier » s'il ne reste rien. (Les mêmes classes que
// commun.nom_fichier, côté Python : Cc, Cf, Zl, Zp.)
export function nomDeFichier(nom, defaut = "fichier") {
  let n = String(nom ?? "").split(/[\\/]/).pop()
    .replace(/[\p{Cc}\p{Cf}\p{Zl}\p{Zp}<>:"|?*]/gu, "_").replace(/\.{2,}/g, ".").replace(/^[\s.]+|[\s.]+$/g, "");
  if (n.length > 150) {
    const ext = (n.match(/\.[\w-]{1,10}$/) || [""])[0];
    n = n.slice(0, 150 - ext.length) + ext;
  }
  return n || defaut;
}

const TYPE_SUR = /^[a-z]+\/[\w.+-]+(;\s*charset=[\w-]+)?$/i;

// Un texte rendu en fichier, enregistré par le navigateur sous ce nom (un Blob : rien ne quitte la page, rien ne
// s'exécute — la politique de sécurité du site n'a rien à permettre de plus).
export function telecharger(nom, texte, type = "application/octet-stream") {
  // un fichier BINAIRE arrive en base 64 : { base64: "…" } (la note PDF, du moteur Python), ou en octets (Uint8Array : les
  // plans, du moteur de RBAR — js/plans.js) ; un texte part tel quel
  const contenu = texte instanceof Uint8Array ? texte
    : texte && typeof texte === "object" && typeof texte.base64 === "string"
      ? Uint8Array.from(atob(texte.base64), (c) => c.charCodeAt(0)) : String(texte ?? "");
  const blob = new Blob([contenu], { type: TYPE_SUR.test(type || "") ? type : "application/octet-stream" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = nomDeFichier(nom);
  a.hidden = true;
  // ce clic-là n'est pas un geste : il ne remonte pas jusqu'à la page, où il refermait la fenêtre de calcul (ou le
  // menu) d'où venait le bouton (verifier_site.js, « télécharger » : la fenêtre reste ouverte)
  a.addEventListener("click", (ev) => ev.stopPropagation());
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 4000);
  return a.download;
}

// ------------------------------------------------------------------ le taux d'une note, écrit à la française
// Le moteur l'a déjà arrondi (commun.pct) ; l'écran l'écrit comme les pastilles du moteur (commun._taux_txt) : au-delà
// de PLAFOND_TAUX, « > 999 % » et la valeur exacte au survol — un taux de huit chiffres débordait de la pastille de
// l'en-tête du téléphone et de la carte de l'accueil. Le seuil est une COPIE de commun.PLAFOND_TAUX (deux langages) :
// tests/test_site_web.py les lie et joue cette fonction.
export const PLAFOND_TAUX = 999;
export function texteTaux(t) {
  const x = typeof t === "number" ? t : (typeof t === "string" && t.trim() ? Number(t) : NaN);
  if (!Number.isFinite(x)) return { texte: "", titre: "" };
  // (réunion de l'étape 5 — tests/test_site_js.py a TROUVÉ les deux copies séparées : le moteur écrit le signe moins « − » d'un nombre
  //  (commun._signe, les écritures de l'écran), cette fonction gardait le trait d'union)
  const [ent, dec] = String(x).replace(/^-/, "\u2212").split(".");
  const fr = (e) => `${e}${dec ? "," + dec : ""}\u00a0%`;
  if (x <= PLAFOND_TAUX) return { texte: fr(ent), titre: "" };
  return { texte: `>\u00a0${PLAFOND_TAUX}\u00a0%`, titre: fr(ent.replace(/\B(?=(\d{3})+(?!\d))/g, "\u202f")) };
}

// ------------------------------------------------------------------ la casse d'une unité, d'un symbole dans un texte en capitales
// Les feuilles écrivent en capitales les en-têtes de tableau et les titres de groupe (.vtab th, .ck-t, .kicker…) : « s = 28 ·
// t = 15 mm » s'y lisait « S = 28 · T = 15 MM », « k [kN/m³] » « K [KN/M³] » (une autre grandeur), η « H », σ « Σ ». Une unité, un
// symbole n'est pas un mot : dans un texte en capitales, ce qui n'est pas un MOT passe dans un <bdi class="casse"> qui garde sa
// casse (css/site.css ; <bdi> : aucune règle du site ne vise cet élément, il n'a pas de style à lui). Un mot : trois lettres et
// plus d'une même casse (ou une majuscule initiale), ou l'un des petits mots du français ; il porte ses traits d'union et ses
// apostrophes (« l'aile », « porte-à-faux »). Tout le reste garde sa casse : une lettre seule (x, k), deux lettres (mm, kg), un
// mélange (kN, MPa), un chiffre, « / », « · » ou « ² » dedans (kN·m, c/t, 2e), une lettre grecque, ce qui est écrit en indice, un mot
// court devant « = » (hef = 100). (Lot DH, étape 5, E1b, 23/12/2026 ; avant : les seules lettres grecques, et aux seuls établis.
// Le bloc « boites » de verifier_site.js le vérifie par SA liste d'unités et de symboles.)
const PETITS_MOTS = new Set("à au ce ça de du en et il la le mi ne ni nu on ou où sa se si un".split(" "));
const ELISIONS = new Set("l d n s c j m t qu jusqu lorsqu puisqu quelqu presqu".split(" "));
// des symboles écrits comme des mots (trois lettres et plus, une seule casse)
const PAS_DES_MOTS = new Set(("rad mrad bar cos sin tan cot log exp adm eff req réq néc fck fyk fyd fcd hef wel wpl iyy izz avz avy beff leff ieff").split(" "));
const UN_MOT = /^(?:\p{Lu}?\p{Ll}{2,}|\p{Lu}{2,})$/u, GRECQUE = /[\u0370-\u03ff\u1f00-\u1fff]/, MINUSCULE = /\p{Ll}/u;
function estUnMot(t) {
  return t.split("-").every((x) => {
    const m = x.split(/['’]/), fin = m.pop();
    if (!m.every((e) => ELISIONS.has(e.toLowerCase()) || UN_MOT.test(e))) return false;
    if (PETITS_MOTS.has(fin.toLowerCase())) return true;
    return fin.length >= 3 && UN_MOT.test(fin) && !PAS_DES_MOTS.has(fin.toLowerCase()) && !GRECQUE.test(fin);
  });
}
// les morceaux [début, fin[ d'un texte en capitales qui gardent leur casse ; ``suite`` : le texte se prolonge en indice (« f<sub>y</sub> »)
export function horsDesMots(texte, suite = false) {
  const out = [];
  const re = /[^\s\u00a0\u202f]+/g;
  for (let m = re.exec(texte); m; m = re.exec(texte)) {
    if (!MINUSCULE.test(m[0])) continue;
    // la ponctuation qui entoure un mot n'est pas de lui : « (mm) », « Portée, », « aile : »
    const g = /^[([{«"“'’¿¡]*/.exec(m[0])[0].length, d = /[)\]}»"”'’.,;:!?…]*$/.exec(m[0].slice(g))[0].length;
    const mot = m[0].slice(g, m[0].length - d), i = m.index + g, fin = i + mot.length;
    if (!mot || !MINUSCULE.test(mot)) continue;
    const symbole = (suite && fin === texte.length) || (mot.length <= 4 && /^[\s\u00a0\u202f]*[=≤≥<>≈]/.test(texte.slice(fin)));
    if (symbole || !estUnMot(mot)) out.push([i, fin]);
  }
  return out;
}
// les sélecteurs des règles qui répondent à ``test``, lus dans les feuilles de la page (celle d'un module aussi), une fois par jeu
// de feuilles
function regleLue(test) {
  let lu = { cle: null, sel: "" };
  return () => {
    const feuilles = [...document.styleSheets].map((f) => { try { return [f.href, f.cssRules]; } catch (e) { return [f.href, []]; } });
    const cle = feuilles.map(([h, r]) => `${h || ""}#${r.length}`).join("|");
    if (cle !== lu.cle) {
      const sel = [];
      const lire = (regles) => { for (const r of regles) { if (r.selectorText && !/::/.test(r.selectorText) && r.style && test(r)) sel.push(r.selectorText); if (r.cssRules && r.cssRules.length) lire(r.cssRules); } };
      feuilles.forEach(([, r]) => lire(r));
      lu = { cle, sel: sel.join(", ") };
    }
    return lu.sel;
  };
}
const titresEnCapitales = regleLue((r) => r.style.textTransform === "uppercase");
const HORS_CASSE = ".casse, svg, script, style, textarea, select, [contenteditable]";
export function garderCasse(racine) {
  const sel = racine && titresEnCapitales();
  if (!sel) return 0;
  const dessus = racine.closest(sel), noeuds = new Set();
  for (const titre of [...(dessus ? [racine] : []), ...racine.querySelectorAll(sel)]) {
    const w = document.createTreeWalker(titre, NodeFilter.SHOW_TEXT);
    for (let t = w.nextNode(); t; t = w.nextNode()) if (MINUSCULE.test(t.data)) noeuds.add(t);
  }
  let n = 0;
  for (const t of noeuds) {
    const p = t.parentElement;
    if (!p || p.closest(HORS_CASSE)) continue;
    const parts = p.closest("sub, sup") ? [[0, t.data.length]] : horsDesMots(t.data, !!t.nextSibling && /^SU[BP]$/.test(t.nextSibling.nodeName));
    if (!parts.length) continue;
    const style = getComputedStyle(p);
    if (style.textTransform !== "uppercase") continue;
    // (dans une boîte flexible ou une grille, un texte est UNE case : il le reste)
    const f = /flex|grid/.test(style.display) ? document.createElement("bdi") : document.createDocumentFragment();
    let i = 0;
    for (const [a, b] of parts) {
      if (a > i) f.append(t.data.slice(i, a));
      const s = document.createElement("bdi");
      s.className = "casse";
      s.textContent = t.data.slice(a, b);
      f.append(s);
      i = b;
    }
    if (i < t.data.length) f.append(t.data.slice(i));
    t.replaceWith(f);
    n++;
  }
  return n;
}
// ------------------------------------------------------------------ un cadre qui défile de côté le montre
// Un tableau se replie par ses colonnes de texte (css/charte.css, .vtab) ; quand il reste plus large que son cadre — un catalogue
// au téléphone —, ou quand une bande d'onglets, de pastilles dépasse sa ligne, « data-bords » dit au cadre de quel côté est la suite :
// « d » (à droite), « g » (à gauche), « gd ». La feuille (css/site.css, [data-bords]) ombre ce bord ; d'un tableau, elle garde la
// première et la dernière colonne à l'écran. Les cadres sont ceux que les feuilles font défiler : lus dans leurs règles.
const DEFILE = new Set(["auto", "scroll"]);
const defilants = regleLue((r) => DEFILE.has(r.style.overflowX));
const cadres = new Map();            // un cadre suivi → ce qu'il contient (observé avec lui)
function direBords(c) {
  const reste = c.scrollWidth - c.clientWidth;
  const bords = reste > 1 ? (c.scrollLeft > 1 ? "g" : "") + (c.scrollLeft < reste - 1 ? "d" : "") : "";
  if (bords === (c.dataset.bords || "")) return;
  if (!bords) { delete c.dataset.bords; return; }
  // (les colonnes gardées à l'écran se posent au bord du cadre, par-dessus sa marge : sans elle, la suite se voyait à côté d'elles)
  if (!c.dataset.bords) { const s = getComputedStyle(c); c.style.setProperty("--marge-g", s.paddingLeft); c.style.setProperty("--marge-d", s.paddingRight); }
  c.dataset.bords = bords;
}
// Un tableau de calcul se replie d'abord par ses colonnes de TEXTE. S'il déborde encore quand elles sont au plus étroit, ses cases de
// valeurs se replient aussi, chacune devant son « = » : « data-serre » (css/charte.css, .vtab). On le mesure quand sa fenêtre s'ouvre
// (avant qu'elle ne se peigne) et quand la largeur de son cadre change ; à largeur égale, jamais deux fois.
let largeurs = new WeakMap();        // un tableau → la largeur de son cadre quand on l'a mesuré
const aSerrer = (c) => [...c.children].filter((t) => t.matches("table.vtab") && c.clientWidth && largeurs.get(t) !== c.clientWidth);
function serrer(c) {
  for (const t of aSerrer(c)) {
    largeurs.set(t, c.clientWidth);
    delete t.dataset.serre;
    const s = getComputedStyle(c), place = c.clientWidth - parseFloat(s.paddingLeft) - parseFloat(s.paddingRight);
    if (Math.max(t.offsetWidth, t.scrollWidth) > place + 1) t.dataset.serre = "1";
  }
}
const tailles = typeof ResizeObserver === "function" ? new ResizeObserver((l) => {
  const vus = new Set();
  for (const { target: e } of l) vus.add(cadres.has(e) ? e : e.parentElement);
  for (const c of vus) if (c && cadres.has(c)) {
    direBords(c);
    if (aSerrer(c).length) requestAnimationFrame(() => serrer(c));      // (à l'image suivante : changer ici une taille observée la relancerait)
  }
}) : null;
function suivreCadres(racine) {
  const sel = tailles && defilants();
  if (!sel) return;
  for (const c of cadres.keys()) if (!c.isConnected) { cadres.get(c).forEach((x) => tailles.unobserve(x)); tailles.unobserve(c); cadres.delete(c); }
  const dessus = racine.closest(sel);
  for (const c of [...(dessus ? [dessus] : []), ...racine.querySelectorAll(sel)]) {
    if (!cadres.has(c)) { tailles.observe(c); cadres.set(c, []); }
    const dedans = [...c.children].slice(0, 40), avant = cadres.get(c);
    if (dedans.length === avant.length && dedans.every((x, i) => x === avant[i])) continue;
    avant.forEach((x) => { if (!dedans.includes(x) && !cadres.has(x)) tailles.unobserve(x); });
    dedans.forEach((x) => tailles.observe(x));
    cadres.set(c, dedans);
  }
}

// Le choix allumé d'une bande qui défile de côté (les vues d'un dessin, le menu d'une bibliothèque, une rangée d'options) s'y voit
// ENTIER, hors du bord estompé : « Section » allumé au bout d'une bande restée au début ne disait plus quelle vue on regarde.
const ESTOMPE = 28;                  // (la largeur du bord estompé : css/site.css, [data-bords] — tests/test_feuilles_boites.py)
export function montrerChoisi(bande) {
  const on = bande && bande.querySelector(".on");
  if (!on || bande.scrollWidth <= bande.clientWidth + 1) return;
  const b = bande.getBoundingClientRect(), o = on.getBoundingClientRect(), marge = ESTOMPE + 4;
  if (o.width + 2 * marge > b.width) bande.scrollLeft += (o.left + o.right - b.left - b.right) / 2;      // (trop large pour ses deux marges : au milieu)
  else if (o.left < b.left + marge) bande.scrollLeft -= b.left + marge - o.left;
  else if (o.right > b.right - marge) bande.scrollLeft += o.right - b.right + marge;
}

// un texte long prend la hauteur de son texte (commun.texte_long ; css/site.css, « field-sizing ») : ce que fait ceci dans un
// navigateur qui ne connaît pas cette propriété
const hauteurs = typeof ResizeObserver === "function" && !CSS.supports("field-sizing", "content")
  ? new ResizeObserver((l) => l.forEach(({ target: t }) => { if (t.scrollHeight) { t.style.height = "auto"; t.style.height = `${t.scrollHeight}px`; } })) : null;
const LONGS = ".field.long > textarea";
function suivreLongs(racine) { if (hauteurs) racine.querySelectorAll(LONGS).forEach((t) => hauteurs.observe(t)); }

// UN observateur, posé une fois sur le corps de la page (js/app.js) : établis, bibliothèques, paramètres, bureau, éditeurs. Il passe
// avant que l'écran ne se peigne ; ses propres écritures ne le relancent pas.
let veille = null;
export function veillerBoites(racine) {
  if (veille || typeof MutationObserver !== "function") return;
  veille = new MutationObserver((l) => {
    const neufs = new Set(), ouvertes = new Set();
    for (const m of l) {
      if (m.type === "characterData") neufs.add(m.target.parentElement);
      else if (m.type === "attributes") { if (m.target.matches(".flyout.on")) ouvertes.add(m.target); }
      else for (const x of m.addedNodes) neufs.add(x.nodeType === 1 ? x : m.target);
    }
    for (const e of neufs) if (e && e.nodeType === 1 && e.isConnected && !e.closest("svg")) { garderCasse(e); suivreCadres(e); suivreLongs(e); }
    if (ouvertes.size) for (const c of cadres.keys()) if ([...ouvertes].some((f) => f.contains(c))) serrer(c);
    veille.takeRecords();
  });
  veille.observe(racine, { childList: true, subtree: true, characterData: true, attributes: true, attributeFilter: ["class"] });
  // (la police du site arrive : les largeurs changent)
  if (document.fonts && document.fonts.addEventListener) document.fonts.addEventListener("loadingdone", () => { largeurs = new WeakMap(); for (const c of cadres.keys()) serrer(c); });
  document.addEventListener("scroll", (ev) => { if (cadres.has(ev.target)) direBords(ev.target); }, { capture: true, passive: true });
  // un choix long s'écrit par-dessus son menu (commun.choix, « data-lu ») : il suit le choix, sans attendre le calcul
  document.addEventListener("change", (ev) => {
    const f = ev.target.matches && ev.target.matches("select") && ev.target.closest(".field.select[data-lu]");
    if (f && ev.target.selectedOptions[0]) f.dataset.lu = ev.target.selectedOptions[0].textContent;
  }, { capture: true });
  if (hauteurs) document.addEventListener("input", (ev) => { const t = ev.target; if (t.matches && t.matches(LONGS)) { t.style.height = "auto"; t.style.height = `${t.scrollHeight}px`; } });
  garderCasse(racine);
  suivreCadres(racine);
  suivreLongs(racine);
}

// ------------------------------------------------------------------ le manifeste du moteur (moteur/manifeste.json)
// Lu une fois par document (revalidé : « no-cache ») — la version du site, l'empreinte de chaque aperçu, la version de
// Pyodide ; ``frais`` le relit (le retour sur l'onglet, js/app.js : une mise en ligne pendant la session se voit).
let manifeste = null;
export function lireManifeste(frais = false) {
  if (frais || !manifeste) {
    const p = manifeste = fetch(new URL("../moteur/manifeste.json", import.meta.url), { cache: "no-cache" })
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error(`manifeste du moteur : ${r.status}`))));
    p.catch(() => { if (manifeste === p) manifeste = null; });
  }
  return manifeste;
}

// ------------------------------------------------------------------ le démarrage du moteur, visible (lot S4, § 3.4)
// Plus de voile plein écran : l'écran est là tout de suite, en LECTURE SEULE tant que le moteur n'a pas répondu. Le
// bandeau .et-demarre (un composant, le même pour les établis et les bibliothèques, R1) dit « Le moteur de calcul
// démarre », avec un chronomètre (aria-hidden : seul l'état se lit) ; il se pose sur sa RANGÉE pleine largeur, juste sous
// la barre du haut (PC, tablette), ET sous l'en-tête du téléphone (dans .mtabs, collée sous .mtop — visible quel que soit
// l'onglet — ou sous .mhead d'une bibliothèque) : chaque format voit le sien, une seule fois (data-zone). Il était DANS la
// barre du haut, déjà pleine à toutes les largeurs : il y effaçait le nom de la note (à 1 440 px : « Poutre » pour
// « Poutres béton armé »), et en erreur sa raison débordait de l'écran et poussait « Recharger » hors de vue (revue S4,
// ecrans-bandeau-barre-tablette) ; sur sa rangée, la phrase entière se lit et la raison passe à la ligne.
export const TEXTE_DEMARRAGE = "Le moteur de calcul démarre";
// la suite du texte : l'écran est en lecture seule ; « aperçu » seulement quand c'en est un (une note rouverte n'est
// jamais un aperçu, C11 : son dernier enregistrement, montré neutre)
export const SUITE_LECTURE = "lecture seule";
export const SUITE_APERCU = "aperçu en lecture seule";
// un démarrage qui DURE (le propriétaire, 15/11/2026 : « le chargement de l'application tourne dans le vide ») : passé ce
// délai sans réponse du moteur — un réseau lent ou coupé en route, un appareil à court de mémoire, un fichier jamais
// arrivé —, le bandeau le DIT et montre « Recharger » ; le démarrage continue (rien n'est arrêté : un moteur qui finit par
// répondre retire le bandeau comme d'habitude). Avant, rien ne bornait l'attente : le chronomètre tournait sans fin.
export const DEMARRAGE_LONG_S = 40;
export const TEXTE_LONG = "Le moteur de calcul tarde à démarrer · réseau lent ? « Recharger » relance le chargement";
const ZONES_BANDEAU = [[".top", "afterend", "rangee"], [".mtabs", "afterbegin", "onglets"], [".mhead", "afterend", "entete"]];
// ce qui marche SANS le moteur, et redevient actif quand son démarrage a échoué (revue S4, ecrans-erreur-export) :
// exporter la note telle qu'elle est enregistrée, imprimer l'écran — jamais les champs, ni la note PDF, ni « ranger »
export const ACTIONS_SANS_MOTEUR = '[data-action="exporter"], [data-action="imprimer"]';
// le texte d'un démarrage raté, le même pour les établis et les bibliothèques : une erreur NOMMÉE de version (le site a
// été mis à jour : js/moteur.js, « perime ») se dit seule — elle se lisait « Le moteur n'a pas pu démarrer : Le site a été
// mis à jour : rechargez la page. Recharger la page ; … » — ; « Recharger » est le bouton du bandeau, le texte ne le
// répète pas
export function texteEchecDemarrage(e, moteur) {
  const m = String((e && e.message) || e || "").trim().replace(/[.\s]+$/, "");
  if (moteur && moteur.perime) return `${m}.`;
  return `Le moteur n'a pas pu démarrer : ${m || "raison inconnue"}. Si cela persiste, utilisez Streamlit.`;
}
export function bandeauDemarrage({ texte = TEXTE_DEMARRAGE, signal } = {}) {
  const noeuds = [];
  // « Le moteur de calcul démarre » se lit toujours entier ; ce qui suit (« · aperçu en lecture seule ») cède la place
  const ecrire = (b, t) => {
    const i = t.indexOf(" · ");
    b.querySelector(".et-demarre-t1").textContent = i < 0 ? t : t.slice(0, i);
    b.querySelector(".et-demarre-t2").textContent = i < 0 ? "" : `\u00a0${t.slice(i + 1)}`;
    b.title = t;
  };
  for (const [sel, ou, zone] of ZONES_BANDEAU) {
    const z = document.querySelector(sel);
    if (!z) continue;
    const b = document.createElement("div");
    b.className = "et-demarre";
    b.dataset.zone = zone;
    b.setAttribute("role", "status");
    b.innerHTML = '<span class="et-demarre-ic" aria-hidden="true"></span>'
      + '<span class="et-demarre-txt"><span class="et-demarre-t1"></span><span class="et-demarre-t2"></span></span>'
      + '<span class="et-demarre-chrono" aria-hidden="true"></span>'
      + '<button type="button" class="btn sm et-demarre-recharger" data-recharger="1" hidden>Recharger</button>';
    ecrire(b, texte);
    if (ou === "afterend") z.after(b);
    else z.prepend(b);
    noeuds.push(b);
  }
  const t0 = performance.now();
  const chrono = () => {
    const s = Math.floor((performance.now() - t0) / 1000);
    noeuds.forEach((b) => {
      b.querySelector(".et-demarre-chrono").textContent = `${s} s`;
      // trop long : le bandeau le dit et « Recharger » apparaît (une seule fois ; jamais par-dessus une erreur)
      if (s >= DEMARRAGE_LONG_S && !b.dataset.etat) {
        b.dataset.etat = "long";
        ecrire(b, TEXTE_LONG);
        b.querySelector("[data-recharger]").hidden = false;
      }
    });
  };
  chrono();
  let minuterie = setInterval(chrono, 1000);
  const arreter = () => { if (minuterie) { clearInterval(minuterie); minuterie = null; } };
  if (signal) signal.addEventListener("abort", arreter, { once: true });
  noeuds.forEach((b) => b.querySelector("[data-recharger]").addEventListener("click", () => location.reload(), { signal }));
  return {
    // le moteur a répondu : le bandeau s'en va
    retirer() { arreter(); noeuds.forEach((b) => b.remove()); },
    // le texte du démarrage change (l'aperçu peint : « · aperçu en lecture seule ») ; rien une fois en erreur, ni une fois
    // le démarrage déclaré trop long (son texte et « Recharger » restent)
    texte(t) { noeuds.forEach((b) => { if (!b.dataset.etat) ecrire(b, t); }); },
    // le démarrage a échoué : le bandeau reste, en rouge, avec la raison et « Recharger »
    erreur(raison) {
      arreter();
      noeuds.forEach((b) => {
        b.dataset.etat = "erreur";
        b.querySelector(".et-demarre-t1").textContent = raison;
        b.querySelector(".et-demarre-t2").textContent = "";
        b.title = raison;
        b.querySelector(".et-demarre-chrono").textContent = "";
        b.querySelector("[data-recharger]").hidden = false;
      });
    },
  };
}

// Les CONTRÔLES d'un écran en lecture seule (inert) : les champs et boutons des zones nommées — pas les panneaux, qui
// restent lisibles, sélectionnables et défilables (aria-busy) ; ni la navigation (liens, rail, thème, le bouton ⋯ du
// téléphone qui ouvre le menu où sont le thème, les modules et « Ouvrir .stab », la croix ✕ qui ferme une fenêtre de
// calcul : fermer, c'est naviguer — revue S4, ecrans-menu-telephone-inerte, ecrans-volet-croix-inerte). Rend de quoi
// les rendre : les contrôles ajoutés depuis (une réponse du moteur refait les cadres) sont relus aussi ; rendre(sel)
// rend actifs pour de bon ceux qui marchent sans le moteur (un démarrage raté : ACTIONS_SANS_MOTEUR).
const CONTROLES = ":is(input, select, textarea, button, [data-action])"
  + ":not([data-theme-toggle]):not([data-modules]):not([data-recharger]):not([aria-controls=\"mmenu\"]):not([data-fermer])";
export function lectureSeule(zones, panneaux) {
  const rendus = [];
  const poser = () => {
    for (const z of zones) {
      document.querySelectorAll(`${z} ${CONTROLES}`).forEach((e) => {
        if (!e.closest("a[href]") && !rendus.some((s) => e.matches(s))) e.setAttribute("inert", "");
      });
    }
  };
  poser();
  panneaux.forEach((s) => document.querySelectorAll(s).forEach((p) => p.setAttribute("aria-busy", "true")));
  return {
    reposer: poser,
    rendre(sel) {
      rendus.push(sel);
      for (const z of zones) document.querySelectorAll(`${z} [inert]`).forEach((e) => { if (e.matches(sel)) e.removeAttribute("inert"); });
    },
    lever() {
      for (const z of zones) document.querySelectorAll(`${z} [inert]`).forEach((e) => e.removeAttribute("inert"));
      panneaux.forEach((s) => document.querySelectorAll(s).forEach((p) => p.removeAttribute("aria-busy")));
    },
  };
}
