// LA RÈGLE « où une ligne peut finir », à l'écran — COPIE NOMMÉE de ndc_pdf/coupures.py (lot DH, étape 5, K3.2).
//
// La règle a UNE source : ndc_pdf/coupures.py (les notes de calcul). Le navigateur ne lit pas du Python : ce fichier en
// est la copie, tables et logique, fonction par fonction, sous les mêmes noms. tests/test_coupures_js.py joue les deux
// langages sur un même corpus (les phrases des photos de référence, un cas par règle) et rougit au premier désaccord :
// une règle se change LÀ-BAS, puis ici — jamais ici seulement. Le détail de chaque règle (1 à 12), ses défauts d'origine
// et le repli de secours (D5, R3, R11) sont écrits dans l'en-tête du fichier Python ; ils ne sont pas répétés.
//
// Ce que l'écran en fait : js/lignes.js (l'observateur) lit les boîtes, appelle ``replier`` et pose les insécables ;
// site/web/verifier_site.js (bloc « lignes ») juge chaque ligne vue avec ``motif``. Aucun des deux n'écrit de règle.
//
// Convention de l'écran : FIN — le signe × + − finit la ligne, il n'ouvre pas la suivante (la convention de Doc.wrap).
// Fonctions PURES : ni document, ni mesure. Aucune dépendance.

export const MOTIF_CHAINE = "après « = » devant une chaîne d'égalités qui finit par une valeur (R11)";
export const FIN = "fin", TETE = "tête";
export const MOTIF_VALEUR = "après « = » devant une valeur";
export const MOTIF_RELATION = "après une relation (elle ouvre la ligne suivante)";

const ens = (s) => new Set([...s]);
export const RELATIONS = ens("≤≥<>≈≠→");
export const SIGNES = new Set(["×", "+", "−", "-"]);
const UNAIRES = new Set(["−", "-", "+", "±"]);
const OPERATEURS_APRES = new Set(["×", "/", "+", "−", "-", "*", "^"]);
const OPS_DANS = ens("×·/+−*^=");
export const INSECABLES = "\u00a0\u202f";
const LIANTS = "\u00a0\u202f\u2009\u2060";
export const PRODUITS = "·×", DIVISION = "/";

export const DESIGNATIONS = new Set(["§", "ø", "n°", "tab.", "tableau", "figure", "fig.", "annexe", "art.", "eurocode", "classe"]);

// les classes de caractères de Python : str.isalpha, str.isdigit (les exposants et les indices en sont), \d, \w
const LETTRE = /\p{L}/u;
const CHIFFRE = /[\p{Nd}\u00b2\u00b3\u00b9\u1369-\u1371\u19da\u2070\u2074-\u2079\u2080-\u2089\u2460-\u2468\u2474-\u247c\u2488-\u2490\u24ea\u24f5-\u24fd\u24ff\u2776-\u277e\u2780-\u2788\u278a-\u2792]/u;
export const estLettre = (c) => !!c && LETTRE.test(c);
export const estChiffre = (c) => !!c && CHIFFRE.test(c);

const NUM = `[(\\[]?[−\\-+±]?\\p{Nd}+(?:[${LIANTS}]\\p{Nd}{3})*(?:[,.]\\p{Nd}+)?`;
const NOMBRE = new RegExp(`^${NUM}$`, "u");
const VALEUR = new RegExp(`^(${NUM})(?:%|[${INSECABLES}](?:[\\p{L}\\p{Nl}\\p{No}]|[µ°%‰]).*)?$`, "u");
const DEBUT_NOMBRE = /^[−\-+±]?\p{Nd}/u;
const SIGLE = /^(?:[A-Z]{1,6}|§+)$/u;
const ELISION = /^[lLdD][’']/u;
const BOULON = /^M\p{Nd}{1,2}$/u;
const CLASSE = /^\p{Nd}{1,2}\.\p{Nd}/u;
const NUMERO_CAPITALE = /^[A-Z]\.?\p{Nd}/u;
const LETTRE_SEULE = /^[A-Z][,;:.)\]]*$/u;
const PETIT_NOMBRE = /^[(\[]?[−\-+±]?\p{Nd}{1,3}$/u;
const GROUPE_3 = /^\p{Nd}{3}(?!\p{Nd})/u;
const TRAIT_REF = /[\p{L}\p{N}_]-$/u;
const PONCT_FIN = ",;:.)]»";

const chars = (t) => [...t];
const premier = (t) => (t ? String.fromCodePoint(t.codePointAt(0)) : "");
const dernier = (t) => { const c = chars(t); return c.length ? c[c.length - 1] : ""; };
const sansFin = (t, fin) => { let n = t.length; while (n && fin.includes(t[n - 1])) n--; return t.slice(0, n); };

// ------------------------------------------------------------------ les formes
export const estNombre = (t) => NOMBRE.test(t);

export function estValeur(mots, k) {
  if (k >= mots.length) return false;
  const t = mots[k];
  if (UNAIRES.has(t) && k + 1 < mots.length && DEBUT_NOMBRE.test(mots[k + 1])) return estValeur(mots, k + 1);
  if (!DEBUT_NOMBRE.test(t)) return false;
  const m = VALEUR.exec(sansFin(t, PONCT_FIN));
  if (!m || chars(m[1]).slice(1).some((c) => OPS_DANS.has(c))) return false;
  return !(k + 1 < mots.length && OPERATEURS_APRES.has(mots[k + 1]));
}

export const motNumerique = (t) => { const c = chars(t); return c.some(estChiffre) && !c.some(estLettre); };

export function estExpressionNumerique(mots, k) {
  if (k >= mots.length || !motNumerique(mots[k])) return false;
  let j = k;
  while (j + 1 < mots.length && OPERATEURS_APRES.has(mots[j + 1])) {
    if (j + 2 >= mots.length || !motNumerique(mots[j + 2])) return false;
    j += 2;
  }
  return true;
}

const OPERATEURS_SYMBOLE = ens("×·/+−*^()[]=<>≤≥≈≠→;:");
export const estSymbole = (t) => { const c = chars(t); return c.some(estLettre) && !c.some((x) => OPERATEURS_SYMBOLE.has(x)); };

export function estChaineValeur(mots, k) {
  if (k + 2 >= mots.length || mots[k + 1] !== "=" || !estSymbole(mots[k])) return false;
  return estValeur(mots, k + 2) || estExpressionNumerique(mots, k + 2) || estChaineValeur(mots, k + 2);
}

export const estMot = (t) => { const c = premier(t); return !!c && (estLettre(c) || "µ°%‰".includes(c)); };

const egalEnFin = (t) => t === "=" || (t.endsWith("=") && chars(t).some(estLettre));

function designation(t) {
  if (ELISION.test(t) && t.length > 2) t = t.slice(2);
  if (SIGLE.test(t)) return "sigle";
  if (DESIGNATIONS.has(t.toLowerCase()) || DESIGNATIONS.has(t.slice(0, 1).toLowerCase() + t.slice(1))) return "mot";
  return null;
}

function numero(mots, k, sorte) {
  const t = mots[k];
  if (estChiffre(premier(t)) || NUMERO_CAPITALE.test(t)) return true;
  if (LETTRE_SEULE.test(t)) return sorte === "mot" || (k + 1 < mots.length && estChiffre(premier(mots[k + 1])));
  return false;
}

// ------------------------------------------------------------------ une coupure
// Pourquoi la coupure entre mots[i] et mots[i + 1] (séparés par une espace ordinaire, tels que l'œil les lit) est
// INTERDITE ; null : elle est permise.
export function motif(mots, i, convention = FIN) {
  const a = mots[i], b = mots[i + 1], fa = dernier(a), db = premier(b);
  if (egalEnFin(a) && (estValeur(mots, i + 1) || estExpressionNumerique(mots, i + 1))) return MOTIF_VALEUR;
  if (egalEnFin(a) && estChaineValeur(mots, i + 1)) return MOTIF_CHAINE;
  if (RELATIONS.has(fa)) return MOTIF_RELATION;
  if (db === "=") return "avant « = »";
  if (estNombre(a) && estMot(b)) return "entre un nombre et son mot";
  const sorte = designation(a);
  if ((sorte && numero(mots, i + 1, sorte)) || (BOULON.test(a) && CLASSE.test(b))) return "entre une désignation et son numéro";
  if (TRAIT_REF.test(a) && estChiffre(db)) return "dans le trait d'union d'une référence";
  if (db && ";:?!»,)]".includes(db)) return "avant une ponctuation haute ou une fermante";
  if (fa && "([«".includes(fa)) return "après une ouvrante";
  if (b === "·") return "avant « · » séparateur";
  if (PETIT_NOMBRE.test(a) && GROUPE_3.test(b)) return "dans les milliers d'un nombre";
  if (UNAIRES.has(a) && estChiffre(db) && (i === 0 || egalEnFin(mots[i - 1]) || RELATIONS.has(dernier(mots[i - 1]))
      || (mots[i - 1] && "([«".includes(dernier(mots[i - 1]))) || SIGNES.has(mots[i - 1]))) return "entre un signe et son nombre";
  if (convention === FIN && SIGNES.has(b)) return "avant × + − (le signe finit la ligne)";
  if (convention === TETE && SIGNES.has(a)) return "après × + − (le signe ouvre la ligne suivante)";
  return null;
}

export const permise = (mots, i, convention = FIN) => motif(mots, i, convention) === null;

// ------------------------------------------------------------------ un repli
// Les LIGNES (listes d'atomes) d'un texte replié selon la règle ; mêmes paramètres que coupures.replier (Python) :
// tient(atomes) ; texte(atome) ; espace(atome) ; insecables(atome) → positions ; scinder(atome, position) → [tête, queue] ;
// signes(atome) → positions ; couper(atome, position) → [tête, queue].
export function replier(atomes, tient, o = {}) {
  const x = options(o);
  if (!atomes.length) return [];
  if (tient(atomes)) return [atomes.slice()];
  const lignes = [];
  let cur = [];
  for (const g of grouper(atomes, x)) {
    const morceaux = tient(g) ? [g] : secours(g, tient, x);
    morceaux.forEach((m, i) => {
      if (cur.length && !tient(cur.concat(m))) { lignes.push(cur); cur = []; }
      cur = cur.concat(m);
      if (i < morceaux.length - 1 && !x.espace(m[m.length - 1])) { lignes.push(cur); cur = []; }
    });
  }
  if (cur.length) lignes.push(cur);
  return lignes;
}

const options = (o) => ({ convention: o.convention || FIN, texte: o.texte || ((a) => a), espace: o.espace || (() => true),
  insecables: o.insecables || null, scinder: o.scinder || null, signes: o.signes || null, couper: o.couper || null });

function motsVisibles(atomes, x) {
  const mots = [];
  let debut = 0, acc = "";
  atomes.forEach((a, k) => {
    acc += x.texte(a);
    if (x.espace(a) || k === atomes.length - 1) { mots.push([acc, debut, k]); debut = k + 1; acc = ""; }
  });
  return mots;
}

export function grouper(atomes, o = {}) {
  const x = options(o), mots = motsVisibles(atomes, x), ts = mots.map((m) => m[0]), groupes = [];
  let debut = 0;
  for (let i = 0; i < mots.length - 1; i++) {
    if (ts[i] && ts[i + 1] && motif(ts, i, x.convention) !== null) continue;
    groupes.push(atomes.slice(mots[debut][1], mots[i][2] + 1));
    debut = i + 1;
  }
  groupes.push(atomes.slice(mots[debut][1]));
  return groupes;
}

export function secours(groupe, tient, o = {}) {
  const x = options(o), morceaux = [];
  let reste = groupe.slice();
  while (!tient(reste)) {
    const coupe = pointDeSecours(reste, tient, x);
    if (!coupe) break;
    morceaux.push(coupe[0]);
    reste = coupe[1];
  }
  morceaux.push(reste);
  return morceaux;
}

const compare = (a, b) => { for (let k = 0; k < a.length; k++) if (a[k] !== b[k]) return a[k] < b[k] ? -1 : 1; return 0; };

function pointDeSecours(reste, tient, x) {
  // 1. devant un « = » ; 2. à la dernière espace ordinaire qui tient
  const ordinaires = [];
  for (let k = 0; k < reste.length - 1; k++) if (x.espace(reste[k])) ordinaires.push(k);
  for (const devantEgal of [true, false]) {
    for (let j = ordinaires.length - 1; j >= 0; j--) {
      const k = ordinaires[j];
      if (devantEgal && !x.texte(reste[k + 1]).startsWith("=")) continue;
      const tete = reste.slice(0, k + 1);
      if (tient(tete)) return [tete, reste.slice(k + 1)];
    }
  }
  // 3. à une espace insécable : de préférence là où la règle couperait
  const candidats = [];
  if (x.insecables && x.scinder) {
    reste.forEach((a, k) => {
      const positions = x.insecables(a);
      if (!positions.length) return;
      const sous = x.texte(a).split(new RegExp(`[${INSECABLES}]`, "u"));
      positions.forEach((p, j) => {
        const [teteA, queueA] = x.scinder(a, p);
        if (!x.texte(teteA).trim() || !x.texte(queueA).trim()) return;
        const tete = reste.slice(0, k).concat([teteA]);
        if (!tient(tete)) return;
        const prefere = j + 1 < sous.length && !!sous[j] && !!sous[j + 1] && permise(sous, j, x.convention);
        candidats.push({ cle: [prefere ? 1 : 0, k, j], tete, queue: [queueA].concat(reste.slice(k + 1)) });
      });
    });
  }
  if (candidats.length) {
    candidats.sort((a, b) => compare(a.cle, b.cle));
    const c = candidats[candidats.length - 1];
    return [c.tete, c.queue];
  }
  // 4. le DERNIER CRAN (R3) : dans une formule d'un seul tenant
  return x.signes && x.couper ? dernierCran(reste, tient, x) : null;
}

function dernierCran(reste, tient, x) {
  const candidats = [];
  let prof = 0;
  reste.forEach((a, k) => {
    const t = x.texte(a), permis = new Set(x.signes(a));
    for (let j = 0; j < t.length; j++) {
      const ch = t[j];
      if (ch === "(" || ch === "[") prof++;
      else if (ch === ")" || ch === "]") prof--;
      else if (permis.has(j) && j > 0 && j < t.length - 1) candidats.push([prof, PRODUITS.includes(ch) ? 0 : 1, k, j]);
    }
  });
  const niveaux = [...new Set(candidats.map((c) => `${c[0]} ${c[1]}`))].map((s) => s.split(" ").map(Number)).sort(compare);
  for (const n of niveaux) {
    const duNiveau = candidats.filter((c) => c[0] === n[0] && c[1] === n[1]).sort((a, b) => compare([b[2], b[3]], [a[2], a[3]]));
    for (const [, , k, j] of duNiveau) {
      const [teteA, queueA] = x.couper(reste[k], j);
      const tete = reste.slice(0, k).concat([teteA]);
      if (tient(tete)) return [tete, [queueA].concat(reste.slice(k + 1))];
    }
  }
  return null;
}

// ------------------------------------------------------------------ le texte ordinaire
export const positionsInsecables = (t) => { const r = []; for (let k = 0; k < t.length; k++) if (INSECABLES.includes(t[k])) r.push(k); return r; };
export const positionsSignes = (t) => { const r = []; for (let k = 0; k < t.length; k++) if (PRODUITS.includes(t[k]) || t[k] === DIVISION) r.push(k); return r; };

// (R3) la tête d'un mot coupé par le dernier cran est COLLÉE au morceau qui la suit (aucune espace entre eux) : ici un
// atome { t, colle } (en Python, une sous-classe de str)
const atome = (t, colle = false) => ({ t, colle });
export const joindre = (atomes) => atomes.map((a) => a.t + (a.colle ? "" : " ")).join("").trim();

// Un texte ordinaire replié : ses lignes (textes) ; tient(ligne) : ce texte tient-il dans la largeur ?
export function lignesTexte(s, tient, convention = FIN) {
  const mots = s.split(" ").filter(Boolean).map((t) => atome(t));
  return replier(mots, (as) => tient(joindre(as)), {
    convention, texte: (a) => a.t, espace: (a) => !a.colle,
    insecables: (a) => positionsInsecables(a.t), scinder: (a, k) => [atome(a.t.slice(0, k)), atome(a.t.slice(k + 1))],
    signes: (a) => positionsSignes(a.t),
    couper: (a, k) => (convention === FIN ? [atome(a.t.slice(0, k + 1), true), atome(a.t.slice(k + 1))]
      : [atome(a.t.slice(0, k), true), atome(a.t.slice(k))]),
  }).map(joindre);
}

export function coupuresPermises(s, convention = FIN) {
  const mots = s.split(" ").filter(Boolean), r = [];
  for (let i = 0; i < mots.length - 1; i++) if (permise(mots, i, convention)) r.push([mots.slice(0, i + 1).join(" "), mots.slice(i + 1).join(" ")]);
  return r;
}
