// L'établi d'un module (garde-corps.html, poutre.html…) : il envoie au moteur ce que l'utilisateur saisit et affiche les
// fragments qu'il reçoit (données, résultat, fenêtres de calcul, sélecteurs, dessins). Il ne calcule rien.
//
// Une seule page pour les trois formats : les fonctions sont les mêmes au PC, à la tablette et au téléphone, seule la
// disposition change (css/site.css). Au téléphone, les onglets Données · Dessin · Résultat choisissent le cadre visible,
// les actions de la barre du haut passent dans un menu, et les volets montent du bas.
//
// Un ÉCRAN MONTABLE (lot S4, REFONTE_ETABLI.md § 3.1, C1, C2) : ce fichier n'a AUCUN effet à son chargement ; js/app.js
// appelle ouvrirEtabli(hote, ctx) quand le corps d'un établi est en place, et fermer() quand il le quitte.
//   - Tout écouteur posé sur le document, la fenêtre ou une requête média l'est avec le signal du montage (ctx.signal) ;
//     les observateurs se déconnectent et les minuteries s'arrêtent à son abandon.
//   - Toute suite d'un « await » s'arrête si l'écran est fermé (fini()) : le corps est déjà celui de l'écran suivant.
//   - L'écran ne touche ni à l'historique, ni à l'adresse, ni au titre : ctx.adresse, ctx.titre, ctx.naviguer.
//   - Le moteur est celui de l'application, partagé ; l'écran lui parle par SON client (ctx.moteur.client()).
//   - La fermeture (fermer) ne bloque pas et ne jette rien : les LECTURES pas encore parties sont abandonnées, les
//     MODIFICATIONS gardées partent et leurs réponses s'appliquent à la NOTE seule (jamais au DOM) ; un refus est remis à
//     l'application (enregistree se résout avec { refus }), qui le dit dans l'écran suivant.
//   - Le DÉMARRAGE est visible (plus de voile, § 3.4) : le bandeau .et-demarre, les contrôles en lecture seule, l'APERÇU
//     d'un calcul neuf (moteur/apercus/<clé>.json) ou le dernier enregistrement d'une note rouverte, montré neutre ;
//     body[data-ecran] dit l'état : demarrage, apercu, pret, erreur.
import * as N from "./notes.js";
import { toast, retirerToast, phrase as composer, montrerChoisi, esc, telecharger, texteTaux, lireManifeste, bandeauDemarrage, lectureSeule, TEXTE_DEMARRAGE, SUITE_LECTURE,
  SUITE_APERCU, ACTIONS_SANS_MOTEUR, texteEchecDemarrage, valeurSaisie, motRefus, segmentAEnvoyer, viderAuFocus } from "./commun.js";
import * as GB from "./gabarit.js";
import { cablerToile, vignetteDe } from "./toile.js";
import { recupererMeteo } from "./meteo.js";
import { SONDE, marquer, marquerUneFois } from "./sonde.js";
import { cablerCompact } from "./compact.js";
import { cablerRangement } from "./rangement.js";
import { poserVerification } from "./marques.js";
import { cablerPanneauBibliotheque } from "./biblio_note.js";
import { plansPdf, prechaufferPlans, ETAPES_PLAN, diagnosticPlans, garderEcranAllume, horodatage } from "./plans.js";
import { cablerPlan } from "./plan.js";
import * as CN from "./carnet.js";

// les actions qui MODIFIENT la note (une note provisoire s'écrit à la première) ; « nouveau », « calculer »,
// « selecteur », « bibliotheque » ne font que la lire
const MODIFIENT = new Set(["modifier", "choisir", "ajouter", "dupliquer", "supprimer", "activer", "fiches"]);
// … et parmi elles, celles qui changent sa DATE (« modifiée le … », l'ordre de « Reprendre ») — toutes, sauf ouvrir un
// autre élément de la note : c'est une lecture (REFONTE_ETABLI.md, lot S3). Rouvrir une note sans rien y changer ne
// change pas sa date : le premier calcul n'en réécrit que les caches (résumé, vignette).
const DATENT = new Set([...MODIFIENT].filter((a) => a !== "activer"));
// SUITE : ce que l'utilisateur peut faire, selon la raison du refus (notes.RAISONS dit la raison)
const SUITE = {
  plein: "Cette note n'est gardée nulle part : exportez-la en fichier .stab pour ne pas la perdre.",
  illisible: "Sa copie de sauvegarde n'a pas pu être faite : rien n'y est écrit, pour ne pas effacer ce qu'elle contient. "
    + "Exportez cette note en fichier .stab pour la garder.",
  indisponible: "Cette note n'est gardée nulle part : exportez-la en fichier .stab pour ne pas la perdre.",
};
const HIST_MAX = 50;
const memoire = { lire(k, d) { try { return JSON.parse(sessionStorage.getItem(k) || "null") ?? d; } catch (e) { return d; } },
  ecrire(k, v) { try { sessionStorage.setItem(k, JSON.stringify(v)); } catch (e) { /* stockage bloqué */ } } };
// l'heure seule aujourd'hui, la date sinon (l'indicateur est court ; la date entière est au survol)
const heure = (t) => (new Date(t).toDateString() === new Date().toDateString()
  ? new Date(t).toLocaleTimeString("fr-BE", { hour: "2-digit", minute: "2-digit" })
  : new Date(t).toLocaleDateString("fr-BE", { day: "numeric", month: "short" }));
const estDessin = (v) => /^\s*<svg/.test(v.svg || "");
// pendant le démarrage, les CONTRÔLES de ces zones sont en lecture seule (inert) — pas les panneaux, qui restent lisibles
// et défilables (aria-busy) ; ni les onglets du téléphone, ni les vues du dessin, ni la navigation
const ZONES_LECTURE = ["#donnees", "#volets", ".top", ".mtop", ".mbar", "#mmenu", ".panel.left .phead .et-elt"];
const PANNEAUX_OCCUPES = ["#donnees", "#resultat", "#stage"];
// les couches de la disposition « phrase » (constantes_site.DISPOSITION_PHRASE), chargées à la demande par leur page seule
const COUCHES_PHRASE = { soudures: () => import("./soudures.js") };
// la mention de l'APERÇU, en tête du résultat (aux trois formats : revue S4, ecrans-apercu-mention — au PC et à la
// tablette, la barre du haut n'a pas la place de la suite du bandeau)
export const MENTION_APERCU = "Aperçu du calcul par défaut, en lecture seule tant que le moteur démarre";
// les onglets du téléphone (l'onglet ouvert est gardé dans l'entrée d'historique de l'écran : un retour le rend)
const ONGLETS = ["donnees", "dessin", "resultat"];

// ``hote`` : le corps de la page ; ``ctx`` : ce que l'application donne (js/app.js) — { jeton, params, module, moteur,
// signal, adresse(url, {remplacer}), titre(t), naviguer(url, opts), attendreEnregistrement(id), annoncer(t) }.
// Rend { fermer } TOUT DE SUITE ; fermer() rend { note, enregistree }.
export function ouvrirEtabli(hote, ctx) {
  const { signal } = ctx;
  let ferme = false;
  const fini = () => ferme || signal.aborted;
  const image = (f) => requestAnimationFrame(() => { if (!fini()) f(); });
  const MODULE = ctx.module;
  const $ = (s, r = document) => r.querySelector(s);
  marquer("etabli_debut");   // la sonde du démarrage (js/sonde.js) : rien sans « ?sonde=1 »

  // ---------------------------------------------------------------- le démarrage, visible tout de suite
  hote.dataset.ecran = "demarrage";
  // (« aperçu » seulement quand l'aperçu est peint : une note rouverte n'en est jamais un, C11)
  const bandeau = bandeauDemarrage({ texte: `${TEXTE_DEMARRAGE} · ${SUITE_LECTURE}`, signal });
  const lecture = lectureSeule(ZONES_LECTURE, PANNEAUX_OCCUPES);
  const client = ctx.moteur.client();
  const refus = [];          // les refus du moteur arrivés après la fermeture : l'application les dit dans l'écran suivant
  let modifsEnVol = 0;       // les modifications envoyées (en file ou parties) dont la réponse n'est pas arrivée
  let note = null;
  const demandee = ctx.params.get("note");   // l'adresse nomme une note (un lien, la carte « Reprendre », un import)

  let fermeture = null;
  function fermer() {
    if (fermeture) return fermeture;
    ferme = true;
    // les lectures pas encore parties sont abandonnées ; les modifications gardées partent et s'appliquent à la note.
    // Sans modification gardée, rien ne s'enregistre après la fermeture : la note n'est pas nommée (l'accueil, monté dans
    // la même tâche, la montrerait « enregistrement en cours » pour rien)
    const garde = modifsEnVol > 0 && !!note;
    const vide = client.fermer();
    const enregistree = garde ? vide.then(() => new Promise((ok) => setTimeout(ok, 0))).then(() => ({ refus: refus.slice() }))
      : Promise.resolve({ refus: [] });
    fermeture = { note: garde ? note.id : null, enregistree };
    return fermeture;
  }

  // la note demandée est peut-être encore en train de s'écrire (l'écran qui l'avait ouverte vient de se fermer) : on
  // l'attend avant de la lire, sinon le premier calcul partirait de l'état d'avant la dernière saisie
  (async () => {
    if (demandee) await ctx.attendreEnregistrement(demandee);
    if (fini()) return;
    monter();
  })();
  return { fermer };

  function monter() {
    const bench = $(".bench");
    const telephone = matchMedia("(max-width: 700px)");
    // l'établi COMPACT (les trois modules béton armé, construire.ETABLI_COMPACT) : l'arborescence de la note à gauche, le
    // dessin au centre, un bloc de résultats par section à droite (js/compact.js) ; les autres modules gardent l'établi d'avant
    const COMPACT = hote.dataset.etabli === "compact";
    // (colonne de gauche compacte, construire.ARBRE_COMPACT) l'emplacement de la ligne de l'élément ouvert, dans l'en-tête
    // du panneau des données
    const ELT = $(".panel.left .phead .et-elt");
    // le module fait sa note PDF dans le navigateur (construire.NOTE_PDF) ; sinon « Note PDF » dit qu'elle arrive bientôt
    const NOTE_PDF = hote.dataset.notePdf === "1";
    // le module a un CARNET (api_web/registre.carnets : ce qui sert d'une note à l'autre — les grues enregistrées du
    // « Générateur SAF ») : il part avec chaque requête et la réponse le rend (js/carnet.js le garde, dans ce navigateur)
    const CARNET = hote.dataset.carnet === "1";
    // la disposition « PHRASE » (constantes_site.DISPOSITION_PHRASE → body[data-disposition="phrase"] : les soudures, une
    // phrase en tête, le dessin, une seule carte). La couche d'interaction du module (js/soudures.js, monterPhrase) se charge
    // ICI et pour elle SEULE ; chaque requête porte la taille de la toile au repos (« toile » : le moteur dessine à ces px, et
    // la retire de l'état avant de le rendre — elle n'entre jamais dans la note). Rien d'autre ne change pour les autres.
    const PHRASE = document.body.dataset.disposition === "phrase" ? COUCHES_PHRASE[MODULE] : null;
    let phrase = null;

    // -------------------------------------------------------------- la note
    note = demandee && N.lire(demandee);
    // une note d'un AUTRE module (un lien recopié d'une autre page) : elle s'ouvre par la page de son module — sans quoi
    // celle-ci ouvrait, sans un mot, un calcul neuf à sa place (l'application y va, en remplaçant cette adresse)
    const ailleurs = !!note && Object.hasOwn(N.MODULES, note.module) && N.moduleServi(note.module) !== MODULE;
    if (ailleurs) { ctx.naviguer(`${N.pageDe(note.module)}?note=${encodeURIComponent(note.id)}`, { remplacer: true }); return; }
    // une note déjà enregistrée, rouverte — ou une note d'un module que celui-ci a ABSORBÉ (notes.moduleServi : « predalle »
    // est servi par la page des dalles) : son état part tel quel au moteur de ce module, qui sait le relire
    const relue = !!note && N.moduleServi(note.module) === MODULE;
    // la note demandée n'est PAS dans ce navigateur (supprimée, enregistrée sur un autre poste, lien partagé) : le message le
    // dit, avec « Importer .stab » ; RIEN n'est créé à sa place — le calcul ouvert est provisoire, comme depuis une carte
    const absente = !!demandee && !note;
    // PROVISOIRE (décision D1, tous les modules depuis le 10/11/2026 ; c'était la poutre et la dalle) : le calcul ouvert
    // depuis sa carte, sans nom ni chantier demandés. La note n'existe qu'en mémoire : RIEN n'est écrit tant que
    // l'utilisateur ne modifie rien (ouvrir pour regarder ne remplit pas la liste des notes). La première saisie, un renommage
    // ou « Enregistrer comme note… » l'écrivent, et l'adresse prend alors ?note=. (« Nouvelle note » de l'accueil, ou une
    // adresse ?nom=…&chantier=…, nomme la note d'abord : elle n'est pas provisoire.)
    const q = ctx.params;
    let provisoire = false;
    // la note EST dans le stockage (rouverte, ou écrite depuis par cet écran) : si elle n'y est plus quand une modification
    // gardée revient, c'est qu'elle a été supprimée — on ne la réécrit pas (revue S4, etat-03)
    let ecrite = relue;
    if (!relue) {
      note = N.nouvelle({ module: MODULE, nom: q.get("nom") || "", chantier: q.get("chantier") || "", dossier: q.get("dossier") || "" });
      provisoire = !["nom", "chantier", "dossier"].some((k) => q.get(k));
      if (!provisoire) ctx.adresse(`?note=${note.id}`);
    }
    // le nom de la note : le champ de la barre du haut (PC, tablette) et celui de l'en-tête du téléphone
    const noms = [...document.querySelectorAll("[data-nom-note]")];
    // ce que la note EST, en une phrase (décision D9 : l'indice réel, à la place de l'étiquette figée « Brouillon ») — une
    // source pour l'étiquette de la barre du haut (construire.etiquette_note) et la 2ᵉ ligne de l'en-tête du téléphone :
    // « Indice B » ; « Non enregistrée » tant que la note est provisoire (au téléphone, l'indicateur d'enregistrement qui
    // précède le dit déjà : « Pas encore enregistré » — la 2ᵉ ligne ne le répète pas)
    const identite = () => (provisoire ? "Non enregistrée" : `Indice ${note.indice || "A"}`);
    function afficherEntete() {
      noms.forEach((n) => { if (n !== document.activeElement) n.value = note.nom || ""; });
      ctx.titre(`${note.nom || N.MODULES[MODULE].nom} · Stab Méthodes`);
      const fil = [note.chantier, note.dossier].filter(Boolean).join(" › ");
      $("#fil-chantier").textContent = fil || "Sans projet";
      document.querySelectorAll("#fil-chantier, #fil-m").forEach((e) => e.toggleAttribute("data-sans-projet", !fil));      // (un mot du site : jamais coupé — css/site.css)
      $("#fil-m").textContent = [provisoire ? "" : identite(), fil || "Sans projet"].filter(Boolean).join(" · ");      // (comme au PC : seul un nom tapé y finit par « … »)
      const ind = $("#et-ind");
      ind.textContent = identite();
      ind.dataset.provisoire = provisoire ? "1" : "";
      ind.title = provisoire ? "Ce calcul n'est pas encore une note : rien n'est écrit tant que vous ne modifiez rien (ou « Enregistrer comme note… »)"
        : `Indice ${note.indice || "A"} de la note (celui de la note PDF et du cartouche)`;
    }
    afficherEntete();
    noms.forEach((n) => n.addEventListener("change", () => { note.nom = n.value.trim() || N.MODULES[MODULE].nom; enregistrer(); apresEntete(); }, { signal }));
    // renommée ou classée : l'en-tête, la liste (établi compact) et le cartouche du dessin le disent tout de suite
    function apresEntete() {
      afficherEntete();
      if (compact) compact.majNote();
      document.querySelectorAll('#stage .cart [data-cart="nom"]').forEach((b) => { b.textContent = note.nom || ""; });
      document.querySelectorAll('#stage .cart [data-cart="chantier"]').forEach((b) => { b.textContent = note.chantier || "—"; });
    }
    noms.forEach((n) => n.addEventListener("keydown", (ev) => { if (ev.key === "Enter") n.blur(); }, { signal }));

    // -------------------------------------------------------------- l'enregistrement : visible aux trois formats
    // Chaque indicateur .et-enr (la barre du haut au PC et à la tablette, la 2ᵉ ligne de l'en-tête au téléphone : le même
    // composant, construire.enregistrement) dit l'état de la DERNIÈRE écriture. Un échec y reste, en rouge, jusqu'à la
    // prochaine écriture réussie, et ouvre une fois le message #et-alerte, qui offre « Exporter .stab ». Aucune règle de la
    // feuille ne les cache : l'ancien texte (.saved .txt) l'était sous 1 360 px par la charte, et l'échec y était muet
    // (verifier_site.js, filtre « enregistrement »).
    // Le texte d'un indicateur : l'ÉTAT (.et-enr-etat), puis, en échec, la RAISON (.et-enr-raison, « : stockage plein »). Au
    // téléphone, la 2ᵉ ligne n'écrit que l'état (la raison n'y tient pas à côté de la pastille de la note) : l'entrée du
    // menu ⋯ (revoir) dit l'échec en entier et rouvre le message.
    const indicateurs = [...document.querySelectorAll(".et-enr")];
    const alerte = $("#et-alerte");
    const revoir = $("[data-revoir-alerte]");
    let alerteDite = "";   // la raison que le message a déjà dite : il ne revient pas à chaque saisie qui échoue
    let alerteEchec = "";  // le texte du message du dernier échec : « revoir » le rouvre
    function direEnregistrement(etat, mot, texte, raison, titre) {
      indicateurs.forEach((e) => {
        e.dataset.enr = etat;
        e.querySelector(".et-enr-mot").textContent = mot;
        e.querySelector(".et-enr-etat").textContent = texte;
        e.querySelector(".et-enr-raison").textContent = raison;
        e.title = titre;
      });
      revoir.hidden = etat !== "echec";
      revoir.querySelector(".et-mi-enr-txt").textContent = etat === "echec" ? texte + raison : "";
    }
    // sorte : « echec » (avec « Exporter .stab »), « info », « absente » (une note demandée qui n'est pas dans ce navigateur :
    // avec « Importer .stab ») ; ``html`` : le texte est un fragment du MOTEUR (un avis d'ouverture, ses indices <sub>), posé
    // comme ses autres fragments
    function direAlerte(sorte, texte, html = false) {
      alerte.classList.toggle("et-info", sorte !== "echec");
      alerte.querySelector(".et-alerte-txt")[html ? "innerHTML" : "textContent"] = texte;
      alerte.querySelector(".et-alerte-stab").hidden = sorte !== "echec";
      alerte.querySelector(".et-alerte-importer").hidden = sorte !== "absente";
      alerte.hidden = false;
    }
    // écrire la note ; ``date`` : sa date de modification avance (une vraie modification) — sinon seuls ses caches (résumé,
    // vignette, l'état relu par le moteur) sont réécrits, à la date d'avant
    function enregistrer({ date = true } = {}) {
      if (provisoire) { provisoire = false; ctx.adresse(`?note=${note.id}`); rangement.libeller(); afficherEntete(); }
      const ok = N.ecrire(note, { date }), b = N.bilan();
      if (ok) {
        ecrite = true;
        direEnregistrement("ok", "Enregistré · ", heure(note.modifie), "", `Enregistré dans ce navigateur · ${N.quand(note.modifie)}`);
        if (alerteDite) { alerteDite = ""; alerteEchec = ""; alerte.hidden = true; }
        // la mémoire des notes était illisible : son texte vient d'être gardé à part (notes.js), on le dit une fois
        if (b.copie) {
          direAlerte("info", "La mémoire des notes de ce navigateur était illisible : son texte est gardé à part, tel quel (l'accueil permet "
            + "de le télécharger). Cette note est enregistrée dans une mémoire neuve.");
        }
        return true;
      }
      const r = N.RAISONS[b.raison] || N.RAISONS.indisponible;
      // (27/12/2026) l'échec en DEUX moitiés insécables, « Non enregistré : » puis sa raison : dans la barre du haut il se replie
      // entre elles, jamais ailleurs (deux lignes au plus — css/site.css)
      const lie = (t) => t.replace(/ /g, "\u00a0");
      direEnregistrement("echec", "", lie("Non enregistré"), `\u00a0: ${lie(r.court)}`, `Non enregistré : ${r.long}`);
      alerteEchec = `Non enregistré : ${r.long}. ${SUITE[b.raison] || SUITE.indisponible}`;
      if (alerteDite !== b.raison) {
        alerteDite = b.raison;
        direAlerte("echec", alerteEchec);
      }
      return false;
    }
    if (relue) direEnregistrement("ok", "Enregistré · ", heure(note.modifie), "", `Enregistré dans ce navigateur · ${N.quand(note.modifie)}`);
    else if (provisoire) {
      direEnregistrement("neuf", "", "Pas encore enregistré", "",
        "Rien n'est écrit tant que vous ne modifiez rien : la note s'enregistre dans ce navigateur à la première saisie");
    } else direEnregistrement("neuf", "", "Pas encore enregistré", "", "La note s'enregistre dans ce navigateur dès le premier calcul");
    if (absente) {
      direAlerte("absente", "Cette note n'est pas dans ce navigateur (supprimée, ou enregistrée sur un autre poste) : importez son fichier .stab "
        + "pour l'ouvrir. Le calcul ouvert ici est neuf ; rien n'est enregistré tant que vous ne le modifiez pas.");
    }
    alerte.addEventListener("click", (ev) => { if (ev.target.closest("[data-fermer-alerte]")) alerte.hidden = true; }, { signal });
    // le menu ⋯ (téléphone) : l'échec en entier ; le toucher rouvre son message (le menu se referme seul, comme pour ses
    // autres entrées)
    revoir.addEventListener("click", () => { if (alerteEchec) direAlerte("echec", alerteEchec); }, { signal });
    // « Enregistrer comme note… » (toute page d'établi) : nommer, ranger, écrire la note provisoire
    const rangement = cablerRangement({ note: () => note, provisoire: () => provisoire,
      apres: () => { const ok = enregistrer(); apresEntete(); return ok; }, signal });

    // -------------------------------------------------------------- le moteur
    let enCours = 0;
    let meteoEnCours = null;   // le chemin du bouton météo dont la récupération court (une à la fois)
    function occupe(plus) {
      if (fini()) return;
      enCours += plus;
      const on = enCours > 0 || !!meteoEnCours;
      document.querySelectorAll(".calcule").forEach((i) => {
        i.classList.toggle("on", on);
        i.textContent = on && !i.closest(".mtop") ? (meteoEnCours ? "Récupération de la météo…" : "Calcul…") : "";
      });
    }

    // ``modification`` : la requête rend un état que l'utilisateur a voulu (annuler, rétablir), quelle que soit l'action.
    // Une requête qui MODIFIE la note est gardée si l'écran se ferme avant sa réponse : la réponse s'applique alors à la
    // note seule (garderApresFermeture) ; une lecture est abandonnée (EcranFerme, avalée sans message).
    async function envoyer(action, extra = {}, { sansHistorique = false, modification = false } = {}) {
      if (fini()) return null;
      const modifie = MODIFIENT.has(action) || modification;
      // GARDE : rien ne modifie la note tant que l'écran n'est pas prêt — l'aperçu, le démarrage, l'erreur ne montrent pas
      // l'état de la note (revue S4, resultats-apercu-dessin-modifiable : sans effet aujourd'hui, aucun contrôle actif de
      // l'aperçu ne modifie ; elle protège un aperçu futur éditable — tests/test_site_web.py la fige)
      if (modifie && hote.dataset.ecran !== "pret") return null;
      occupe(1);
      if (modifie) modifsEnVol++;
      let avant = null, r;
      try {
        marquerUneFois("requete1_envoyee");
        r = await client.demander(() => {
          avant = note.etat;
          const etat = phrase && note.etat && typeof note.etat === "object" ? { ...note.etat, toile: phrase.toile() } : note.etat;
          return { module: MODULE, action, etat, ...(CARNET ? { carnet: CN.lire(MODULE) } : {}), ...extra };
        }, { modifie });
      } catch (e) {
        if (e && e.name === "EcranFerme") return null;
        throw e;
      } finally { occupe(-1); if (modifie) modifsEnVol--; }
      // le carnet que le moteur rend (une grue enregistrée, retirée) se garde tout de suite — même l'écran fermé
      if (CARNET && r && r.ok && Array.isArray(r.carnet)) CN.ecrire(MODULE, r.carnet);
      if (fini()) { if (modifie) garderApresFermeture(r, action, avant, modification); return null; }
      marquerUneFois("reponse1_recue");
      if (!r.ok) {
        console.error(r.trace || r.erreur);
        dernierRefus = { erreur: String(r.erreur || ""), mort: !!r.mort };
        if (!modifie) { toast(`Le moteur a refusé : ${r.erreur}`, true); return null; }
        // une MODIFICATION refusée (ou un moteur tombé) : la note n'a pas changé — les cadres reviennent à la dernière
        // réponse du moteur (les champs à ses valeurs, le dessin, le résultat qui va avec), et le message le dit : la valeur
        // tapée restait dans son champ, face au résultat de l'ancienne (revue S4, etat-02)
        if (derniere) peindre(derniere);
        toast(`Le moteur a refusé : ${String(r.erreur || "").replace(/[.\s]+$/, "")}. La saisie n'est pas prise : les données sont revenues au dernier calcul.`, true);
        return null;
      }
      if (r.etat) {
        if (!sansHistorique) retenir(action, avant, r.etat);
        // la date de la note n'avance que si son état CHANGE par une action qui modifie (une saisie refusée, un choix
        // identique, le premier calcul d'une note rouverte ne la changent pas)
        const date = (modification || DATENT.has(action)) && JSON.stringify(avant) !== JSON.stringify(r.etat);
        appliquer(r, action, date);
      }
      return r;
    }

    // une modification partie avant la fermeture, dont la réponse arrive après (C1) : la NOTE seule — son état, ses caches,
    // son écriture, et l'adresse de SA propre entrée d'historique si elle était provisoire (C3) ; jamais le DOM ni le titre.
    // Un refus est gardé pour l'écran suivant.
    // Chaque refus NOMME la note et son module : dit dans l'écran suivant, « Saisie refusée : h : … » se lisait comme un
    // refus du module ouvert (revue S4, resultats-refus-ecran-suivant-anonyme ; app.js ne le préfixe pas une seconde fois).
    // Une note SUPPRIMÉE entre-temps (l'accueil, un autre onglet) n'est pas réécrite : on le dit (etat-03).
    function garderApresFermeture(r, action, avant, modification) {
      const de = `« ${note.nom || N.MODULES[MODULE].nom} » (${N.MODULES[MODULE].nom}) : `;
      if (!r || !r.ok) {
        refus.push(`${de}Le moteur a refusé : ${String(r ? r.erreur : "pas de réponse").replace(/[.\s]+$/, "")}. La dernière saisie n'est pas enregistrée.`);
        return;
      }
      if (r.message) refus.push(de + r.message);
      if (!r.etat) return;
      if (ecrite && ["lue", "absente"].includes(N.memoire().etat) && !N.lire(note.id)) {
        refus.push(`${de}la note a été supprimée de ce navigateur : sa dernière saisie n'y est pas réécrite.`);
        return;
      }
      const date = (modification || DATENT.has(action)) && JSON.stringify(avant) !== JSON.stringify(r.etat);
      note.etat = r.etat;
      note.resume = r.resume;
      if (note.module !== MODULE) note.module = MODULE;
      const v = (r.vues || []).find((x) => /^\s*<svg/.test(x.svg || ""));
      note.vignette = v ? vignetteDe(v.svg) : "";
      const etait = provisoire;
      provisoire = false;
      if (!N.ecrire(note, { date: etait || date })) {
        const raison = N.RAISONS[N.bilan().raison] || N.RAISONS.indisponible;
        refus.push(`${de}la dernière saisie n'a pas été enregistrée : ${raison.long}.`);
        return;
      }
      ecrite = true;
      if (etait) ctx.adresse(`?note=${note.id}`);
    }

    // -------------------------------------------------------------- annuler, rétablir (établi compact)
    // Chaque modification RÉUSSIE garde l'état d'avant (50 au plus) ; « Annuler » le rend au moteur, qui recalcule, et la
    // note s'enregistre. Une nouvelle modification efface ce qu'on pouvait rétablir. Ouvrir un autre élément n'est pas une
    // modification. Dans un champ, Ctrl+Z reste celui du champ.
    const hist = { avant: [], apres: [] };
    function retenir(action, avant, apres) {
      if (!COMPACT || !avant || !MODIFIENT.has(action) || action === "activer") return;
      if (JSON.stringify(avant) === JSON.stringify(apres)) return;
      hist.avant.push(avant);
      if (hist.avant.length > HIST_MAX) hist.avant.shift();
      hist.apres.length = 0;
      majHistorique();
    }
    function majHistorique() {
      document.querySelectorAll("[data-historique]").forEach((b) => {
        b.disabled = !(b.dataset.historique === "annuler" ? hist.avant : hist.apres).length;
      });
    }
    let enHistorique = false;
    async function historiser(sens) {
      const de = sens === "annuler" ? hist.avant : hist.apres, vers = sens === "annuler" ? hist.apres : hist.avant;
      if (!de.length || enHistorique) return;
      enHistorique = true;
      try {
        vers.push(note.etat);
        const voulu = de.pop();
        majHistorique();
        // (l'état d'avant part au moteur : « calculer » le rend, la note change — sa date avance)
        const r = await envoyer("calculer", { etat: voulu }, { sansHistorique: true, modification: true });
        if (r) toast(sens === "annuler" ? "Modification annulée" : "Modification rétablie");
      } finally { enHistorique = false; }
    }
    document.addEventListener("click", (ev) => {
      const b = ev.target.closest("[data-historique]");
      if (b && !b.disabled) historiser(b.dataset.historique);
    }, { signal });
    document.addEventListener("keydown", (ev) => {
      if (!COMPACT || !(ev.ctrlKey || ev.metaKey) || ev.altKey) return;
      if (ev.target.closest && ev.target.closest("input, textarea, select, [contenteditable]")) return;
      const k = ev.key.toLowerCase();
      if (k === "z" && !ev.shiftKey) { ev.preventDefault(); historiser("annuler"); }
      else if ((k === "z" && ev.shiftKey) || k === "y") { ev.preventDefault(); historiser("retablir"); }
    }, { signal });

    // -------------------------------------------------------------- l'affichage
    // la rubrique OUVERTE des données (UNE seule à la fois — le propriétaire, 13/11/2026 : « quand on appuie sur Armatures,
    // les autres se ferment », pour la lisibilité ; une rubrique fermée garde sa ligne de résumé) ; gardée pour la session
    const ouvertes = new Set(memoire.lire(`stab.sec.${MODULE}`, []));
    // un VOLET dépliable des données (<details data-volet="k"> : le volet « Détails » de la fiche du catalogue des cornières,
    // api_web/corniere.py) garde son état d'ouverture d'un calcul à l'autre — le cadre est refait à chaque saisie — et pour la
    // session, comme les rubriques ; replié par défaut (le moteur ne l'ouvre jamais)
    const volets = new Set(memoire.lire(`stab.volets.${MODULE}`, []));
    function poserVolets(zone) {
      zone.querySelectorAll("details[data-volet]").forEach((d) => { d.open = volets.has(d.dataset.volet); });
    }
    function garderRubriques() {
      memoire.ecrire(`stab.sec.${MODULE}`, [...ouvertes]);
    }
    // ouvre la rubrique « cle » et referme toutes les autres (cle nulle : toutes fermées)
    function ouvrirSeule(cle) {
      $("#donnees").querySelectorAll(".sec[data-sec]").forEach((x) => x.classList.toggle("open", x.dataset.sec === cle));
      ouvertes.clear();
      if (cle) ouvertes.add(cle);
      garderRubriques();
    }
    let premier = true;
    let vueCourante = null;
    let derniere = null;       // la dernière réponse du moteur peinte (pas l'aperçu) : une modification refusée y revient
    let dernierRefus = null;   // le dernier refus du moteur : { erreur, mort }
    const toile = cablerToile({ bench, stage: $("#stage"), barre: $("#zoom"), signal });
    // l'établi compact : la sélection données ↔ dessin, la section courante, les colonnes réglables (js/compact.js)
    const compact = COMPACT ? cablerCompact({
      cle: MODULE, note: () => note, ouvrirRubrique, envoyer, signal,
      vue: { courante: () => vueCourante, choisir: choisirVue, ajuster: () => image(() => toile.vue(vueCourante)) },
    }) : null;

    // le PLAN qui se manipule (js/plan.js : un objet du dessin se déplace, se tourne, une cote se tape — le moteur écrit dans
    // le dessin ce que chaque geste règle), et les contrôles « data-agir » du résultat et du dessin
    cablerPlan({ bench, stage: $("#stage"), envoyer, ouvrirRubrique, notes: N, toast, signal,
      // une PIÈCE du dessin ouvre son sélecteur (celui que le résultat ouvre : la même liste, le même moteur) ou mène à son
      // champ des données ; le plein écran se quitte d'abord — la fenêtre et la colonne sont SOUS la toile agrandie
      ouvrirSelecteur: (role, ancre) => { toile.quitterPleinEcran(); return ouvrirSelecteur(role, ancre); },
      allerAuChamp: (chemin, souris) => allerAuChamp(chemin, souris) });
    // la disposition « phrase » (voir PHRASE) : la couche montée sur les trois cadres, qui survivent aux réponses ; elle
    // n'envoie que des « modifier » et, la toile changée de taille, un « calculer » (relire). Chargée avant le premier calcul
    // (le démarrage l'attend : le premier dessin est rendu à la taille de la toile).
    const phrasePrete = PHRASE ? PHRASE().then((m) => {
      if (fini()) return;
      phrase = m.monterPhrase({ donnees: $("#donnees"), stage: $("#stage"), resultat: $("#resultat"), toast, signal,
        envoyer: ({ chemin, valeur }) => envoyer("modifier", { chemin: Array.isArray(chemin) ? chemin : String(chemin).split("/"), valeur }),
        relire: () => (hote.dataset.ecran === "pret" ? envoyer("calculer", {}, { sansHistorique: true }) : Promise.resolve(null)) });
    }).catch((e) => { console.error(e); if (!fini()) toast("La phrase des soudures n'a pas pu se charger : les données restent modifiables par le dessin.", true); }) : null;

    function appliquer(r, action, date = false) {
      note.etat = r.etat;
      note.resume = r.resume;
      // une note d'un module absorbé (« predalle ») : le moteur de CE module l'a relue et rend son état dans sa propre
      // forme — la note devient une note de ce module, une fois pour toutes (l'accueil, le .stab et les prochaines
      // ouvertures la connaissent ainsi ; rien de l'ancienne note n'est perdu, docs/site/DALLES_FUSION.md § 2.1)
      if (note.module !== MODULE) note.module = MODULE;
      // la vignette de l'accueil : le premier DESSIN (une vue peut être un tableau, illisible en vignette)
      const v = (r.vues || []).find((x) => /^\s*<svg/.test(x.svg || ""));
      note.vignette = v ? vignetteDe(v.svg) : "";
      // une note provisoire ne s'écrit qu'à la première action qui la modifie ; une note écrite garde ses caches à jour, et
      // sa date n'avance qu'à une vraie modification
      if (provisoire ? MODIFIENT.has(action) : true) enregistrer({ date: provisoire || date });
      peindre(r);
      // l'AVIS d'ouverture d'un module (une note d'avant dont les chiffres changent, un nom coupé : « avis », dit une fois, en
      // tête de son résultat) : là où le résultat ne se VOIT pas — le téléphone s'ouvre sur l'onglet Données —, le même texte
      // dans le message de la page (#et-alerte, un composant des trois formats), qui reste jusqu'à ce qu'on le ferme (un
      // échec d'enregistrement déjà dit garde la place)
      if (Array.isArray(r.avis) && r.avis.length && !$("#resultat").checkVisibility() && (alerte.hidden || alerte.classList.contains("et-info"))) {
        direAlerte("info", r.avis.join(" "), true);
      }
      if (r.message) toast(r.message, true);
      else if (r.info) toast(r.info);       // une action réussie (C.Info) : dite sans l'alarme d'un refus
    }
    // les CADRES d'une réponse : statut, résumé, résultat, volets, vues, données. Le premier calcul et chaque calcul les
    // peignent par ici ; l'APERÇU aussi (``apercu`` : ni la note, ni « premier », ni l'historique, ni l'enregistrement — un
    // aperçu ne décide pas de ce que l'écran garde)
    function peindre(r, apercu = false) {
      if (!apercu) derniere = r;
      $("#statut").innerHTML = r.statut_html || "";
      afficherResume(r.resume || {});
      // le résultat refait garde sa position de lecture (une liste de contrôle dépliée, une justification qu'on vient de
      // valider : on reste à l'endroit où l'on travaillait)
      const defR = $("#resultat .pbody") ? $("#resultat .pbody").scrollTop : 0;
      // (le nom de l'élément peut être un champ de la tête des résultats, colonne de gauche compacte : la frappe en cours y survit aussi)
      const saisieR = saisieEnCours($("#resultat"));
      // le menu « Exporter » ouvert le RESTE quand un calcul refait le résultat : une valeur changée puis « Exporter » touché
      // aussitôt — le champ perd le focus, le calcul part, sa réponse arrive menu ouvert. Elle le refermait : sur la tablette
      // du propriétaire (plus lente), le menu se refermait avant même d'être vu (12/11/2026, harnais « exporter »)
      const exportOuvert = !!$("#resultat .et-exp .et-mn-l:not([hidden])");
      $("#resultat").innerHTML = r.resultat;
      poserVerification($("#resultat"), MODULE);    // « Module vérifié · LLE · 11/11/2026 », au pied (js/marques.js)
      poserVolets($("#resultat"));                  // un volet du résultat (les hypothèses repliées, charte E27) garde son état
      if (defR && $("#resultat .pbody")) $("#resultat .pbody").scrollTop = defR;
      reprendreSaisie($("#resultat"), saisieR);
      if (exportOuvert && $("#resultat .et-exp [data-menu]")) $("#resultat .et-exp [data-menu]").click();
      const ouvert = $(".flyout.on.calcul");
      $("#volets").innerHTML = r.volets || "";
      if (ouvert) ouvrir(ouvert.id, $(`#resultat [data-calcul="${ouvert.id.slice(3)}"]`), true);
      afficherVues(r.vues || [], r.phrase || "");
      afficherDonnees(r.elements || "", r.donnees, apercu);
    }
    // l'APERÇU d'un calcul neuf (S4-D7, C12) : la réponse « nouveau » calculée à la construction (construire.py, un
    // processus neuf par module) — égale à la première réponse du moteur —, peinte pendant qu'il démarre, sans toucher la note
    // Il le DIT, en tête du résultat (un composant des trois formats) : la première vraie réponse refait le résultat et
    // efface la mention ; le bandeau prend « · aperçu en lecture seule » (au téléphone, il se lit en entier)
    function peindreApercu(r) {
      peindre(r, true);
      const m = document.createElement("p");
      m.className = "et-apercu-mention";
      m.setAttribute("role", "note");
      m.textContent = MENTION_APERCU;
      $("#resultat").prepend(m);
      bandeau.texte(`${TEXTE_DEMARRAGE} · ${SUITE_APERCU}`);
    }

    // le taux de la note dans l'en-tête du téléphone (le moteur l'a déjà arrondi : on l'écrit à la française)
    function afficherResume(res) {
      const c = $("#chip-m");
      const avecTaux = !N.etatSansVerdict(res) && res.taux !== null && res.taux !== undefined;      // (sans verdict : son état, pas un taux)
      c.className = `mchip chip ${res.niveau === "x" ? "r" : avecTaux && ["p", "f", "v", "r"].includes(res.niveau) ? res.niveau : "c"}`;
      // un module de consultation (niveau « i ») n'a pas de taux : son statut n'apprend rien, la place va au nom ; un taux
      // de plus de 999 % s'écrit « > 999 % » (la valeur exacte au survol), comme les pastilles du moteur ; un statut trop
      // long pour l'en-tête a sa forme courte (res.court, commun.STATUTS_COURTS), le statut entier au survol
      // (25/12/2026) le verdict est un MOT — « Conforme », « À vérifier », « Non conforme » — plus un pourcentage : le
      // taux se lit dans le résultat, sur la ligne qui gouverne (il reste au survol)
      const tx = texteTaux(avecTaux ? res.taux : null);
      const mot = res.court || (res.statut || "").split(",")[0];
      c.textContent = res.niveau === "i" ? "" : mot;
      c.title = avecTaux ? `${res.statut} · ${tx.titre || tx.texte} · voir le résultat` : (res.court ? `${res.statut} · voir le résultat` : "Voir le résultat");
      c.hidden = !c.textContent;
    }

    // une note ROUVERTE pendant le démarrage (C11) : sa vignette et son dernier résumé, NEUTRES — aucune pastille de niveau
    // (c'est un cache, peut-être calculé par un moteur plus ancien) —, la liste en squelette ; jamais les valeurs par défaut
    function montrerRouverte() {
      const res = note.resume || {};
      const tx = N.etatSansVerdict(res) ? { texte: "" } : texteTaux(res.taux);
      $("#statut").textContent = "";
      const c = $("#chip-m");
      c.className = "mchip chip c";
      c.textContent = "";
      c.hidden = true;
      $("#resultat").innerHTML = `<div class="pbody"><div class="et-rouverte"><b>${esc(note.nom || "")}</b>`
        + (tx.texte ? `<span class="et-rv-taux">${esc(tx.texte)}</span>` : "")
        + (res.statut ? `<span>${esc(res.statut)}</span>` : "")
        + `<small>dernier enregistrement · ${esc(N.quand(note.modifie))} · recalcul en cours</small></div></div>`;
      $("#donnees").innerHTML = `<div class="et-squelette" aria-hidden="true">${"<i></i>".repeat(9)}</div>`;
      if (/^\s*<svg/.test(note.vignette || "")) {
        $("#stage").innerHTML = `<div class="view on"><div class="sheet"><div class="draw dessin">${note.vignette}</div></div></div>`;
      }
    }

    // le champ en cours de frappe survit au rafraîchissement d'un cadre (#donnees ; #resultat, où le nom de l'élément peut
    // être un champ) : un calcul qui revient pendant qu'on tape dans un autre champ ne doit ni effacer ce qu'on tape, ni le
    // valider à notre place
    function saisieEnCours(zone) {
      const el = document.activeElement && zone.contains(document.activeElement) ? document.activeElement : null;
      if (!el || !el.dataset.chemin) return null;
      const brouillon = (el.tagName === "INPUT" || el.tagName === "TEXTAREA") && el.type !== "checkbox" && el.type !== "file" && el.value !== el.defaultValue
        ? { valeur: el.value, debut: el.selectionStart, fin: el.selectionEnd } : null;
      return { chemin: el.dataset.chemin, brouillon };
    }
    function reprendreSaisie(zone, s) {
      if (!s) return;
      const el = zone.querySelector(`[data-chemin="${CSS.escape(s.chemin)}"]:not(button)`);
      if (!el) return;
      if (s.brouillon) el.value = s.brouillon.valeur;
      el.focus({ preventScroll: true });
      if (s.brouillon) { try { el.setSelectionRange(s.brouillon.debut, s.brouillon.fin); } catch (e) { /* champ sans curseur */ } }
    }

    function afficherDonnees(elements, html, apercu = false) {
      const zone = $("#donnees");
      const saisie = saisieEnCours(zone);
      const saisieElt = ELT ? saisieEnCours(ELT) : null;
      const defile = zone.scrollTop;
      zone.innerHTML = elements + html;
      // (colonne compacte) la LIGNE de l'élément ouvert — son nom, la liste, copier, supprimer — monte dans l'en-tête du
      // panneau, à côté d'« Annuler » et « Rétablir » (construire.compact : l'emplacement .et-elt) ; un nom en cours de
      // frappe survit au calcul qui revient
      if (ELT) {
        const ligne = zone.querySelector(".et-elsel");
        ELT.replaceChildren(...(ligne ? [ligne] : []));
        reprendreSaisie(ELT, saisieElt);
      }
      separerNoms(zone);
      // UNE rubrique ouverte, gardée d'un calcul à l'autre : celle de la session ; à la première ouverture, celle que le
      // moteur ouvre (à défaut, la première) ; une mémoire d'avant (plusieurs rubriques) n'en garde que la première
      // (l'aperçu les montre ainsi, sans rien en garder)
      const secs = [...zone.querySelectorAll(".sec[data-sec]")];
      let ouverte = secs.map((s) => s.dataset.sec).find((k) => ouvertes.has(k));
      // … et quand la mémoire nomme une rubrique qui n'existe plus (le « Prix des grues » : la rubrique « Base des prix »
      // disparaît une fois la base importée), la rubrique que le moteur ouvre ; tout refermé à la main le reste
      const perimee = ouvertes.size > 0 && ouverte === undefined;
      if ((premier || perimee) && ouverte === undefined) ouverte = (secs.find((s) => s.classList.contains("open")) || (COMPACT ? secs[0] : null) || {}).dataset?.sec;
      secs.forEach((s) => s.classList.toggle("open", s.dataset.sec === ouverte));
      if (!apercu && secs.length) { ouvertes.clear(); if (ouverte) ouvertes.add(ouverte); }
      if (!apercu) premier = false;
      poserVolets(zone);
      zone.scrollTop = defile;
      marquerMeteo();
      reprendreSaisie(zone, saisie);
      if (compact) compact.rafraichir();
    }
    // (« toggle » ne remonte pas : écouté à la capture) un volet qu'on ouvre ou referme à la main est gardé — dans les
    // données (la fiche du catalogue) comme dans le résultat (les hypothèses repliées, charte E27)
    const garderVolet = (ev) => {
      const d = ev.target;
      if (!(d instanceof HTMLDetailsElement) || !d.dataset.volet) return;
      if (d.open) volets.add(d.dataset.volet); else volets.delete(d.dataset.volet);
      memoire.ecrire(`stab.volets.${MODULE}`, [...volets]);
    };
    ["#donnees", "#resultat"].forEach((z) => $(z).addEventListener("toggle", garderVolet, { capture: true, signal }));

    // « Dans cette note » : chaque élément s'écrit « nom · dimensions ». Le nom passe dans son propre <span class="nom">
    // pour que ce soit LUI qui se coupe (points de suspension) quand la place manque, jamais les dimensions qui le suivent.
    function separerNoms(zone) {
      zone.querySelectorAll(".ni .t").forEach((t) => {
        if (t.querySelector(":scope > .nom")) return;
        const avant = [];
        for (const n of t.childNodes) { if (n.nodeType === 1 && n.tagName === "SPAN") break; avant.push(n); }
        if (!avant.length) return;
        const nom = document.createElement("span");
        nom.className = "nom";
        avant.forEach((n) => nom.append(n));
        nom.normalize();
        if (nom.lastChild && nom.lastChild.nodeType === 3) nom.lastChild.data = nom.lastChild.data.replace(/\s+$/, "");
        t.prepend(nom);
      });
    }

    // « mm · à l'échelle » : sur un dessin seulement — pas sur un tableau (vue HTML), ni sur une vue que le module dit hors
    // échelle (une courbe, un diagramme : « echelle »: false). L'établi compact ne l'écrit pas : le dessin s'ajuste à la
    // feuille, il n'est à aucune échelle d'impression (les cotes disent les dimensions).
    const echelle = (v) => !COMPACT && v.echelle !== false && estDessin(v);
    // le titre d'une vue : l'EN-TÊTE technique que le module compose (« entete » : la section, ses aciers, ses étriers, la
    // bande des efforts), sinon le titre et la légende
    const titreVue = (v) => (v.entete ? `<div class="stitle et-stitle">${v.entete}</div>`
      : `<div class="stitle"><b>${esc(v.titre)}</b>${v.legende ? `<span class="leg">${esc(v.legende)}</span>` : ""}${echelle(v) ? '<span class="scale">mm · à l\'échelle</span>' : ""}</div>`);

    function afficherVues(vues, phrase) {
      const onglets = $("#vues"), stage = $("#stage");
      bench.classList.toggle("sans-vue", !vues.length);
      if (!vues.length) {
        // un module de consultation peut n'avoir aucune vue pour une note : rien d'anormal, on le dit sans alarmer
        onglets.innerHTML = "";
        stage.innerHTML = '<div class="sansvue">Pas de dessin pour cette note.</div>';
        toile.vue(null);
        return;
      }
      if (!vues.some((v) => v.cle === vueCourante)) vueCourante = vues[0].cle;
      // (une vue peut porter des CHAMPS — le détail du prix des grues : une quantité, un prix forcé) : le champ en cours de
      // frappe survit au rafraîchissement, comme dans les données ; la feuille garde sa position de lecture
      const saisieS = saisieEnCours(stage);
      const defS = [...stage.querySelectorAll(".view .sheet")].map((x) => [x.closest(".view").dataset.vue, x.scrollTop]);
      onglets.innerHTML = vues.map((v) => `<button type="button" data-vue="${esc(v.cle)}" class="${v.cle === vueCourante ? "on" : ""}">${esc(v.court)}</button>`).join("");
      const date = new Date().toLocaleDateString("fr-BE");
      const cart = `<div class="cart"><div><span>Note</span><b data-cart="nom">${esc(note.nom || "")}</b></div><div><span>Chantier</span><b data-cart="chantier">${esc(note.chantier || "—")}</b></div>`
        + `<div class="ind"><span>Indice</span><b>${esc(note.indice || "A")}</b></div><div class="dt"><span>Date</span><b>${date}</b></div>`
        + `<div class="mark"><i></i><span>Stab Méthodes</span></div></div>`;
      // chaque vue porte SA légende ; la phrase du module (la note en une ligne) se lit sous le titre de la première
      stage.innerHTML = vues.map((v, i) => `<div class="view${v.cle === vueCourante ? " on" : ""}" data-vue="${esc(v.cle)}"><div class="sheet">${titreVue(v)}`
        + `${i === 0 && phrase ? `<div class="sphrase">${phrase}</div>` : ""}`
        + `<div class="draw${estDessin(v) ? " dessin" : " bloc"}">${v.svg}</div>${cart}</div></div>`).join("");
      defS.forEach(([k, t]) => { const f = stage.querySelector(`.view[data-vue="${CSS.escape(k)}"] .sheet`); if (f && t) f.scrollTop = t; });
      reprendreSaisie(stage, saisieS);
      toile.vue(vueCourante);
    }

    // (téléphone) le message de la page (#et-alerte) se pose sous le bas RÉEL des onglets : le bandeau du démarrage les
    // agrandit — à 118 px fixes, le message les recouvrait (revue S4, ecrans-alerte-couvre-onglets) ; .mtabs est collée
    // sous l'en-tête (sticky) : son bas ne bouge qu'avec sa taille
    const barreOnglets = $(".mtabs");
    if (barreOnglets) {
      const racine = document.documentElement;
      const basOnglets = new ResizeObserver(() => {
        if (!fini()) racine.style.setProperty("--mtabs-bas", `${Math.round(barreOnglets.getBoundingClientRect().bottom)}px`);
      });
      basOnglets.observe(barreOnglets);
      signal.addEventListener("abort", () => basOnglets.disconnect(), { once: true });
      signal.addEventListener("abort", () => racine.style.removeProperty("--mtabs-bas"), { once: true });
    }

    function choisirVue(k) {
      if (!bench.querySelector(`#vues [data-vue="${CSS.escape(k)}"]`)) return;
      vueCourante = k;
      bench.querySelectorAll("[data-vue]").forEach((e) => e.classList.toggle("on", e.dataset.vue === vueCourante));
      montrerChoisi($("#vues"));
      toile.vue(vueCourante);
    }
    $("#vues").addEventListener("click", (ev) => {
      const b = ev.target.closest("[data-vue]");
      if (!b) return;
      choisirVue(b.dataset.vue);
      if (compact) compact.vueChoisie(vueCourante);
    }, { signal });

    // -------------------------------------------------------------- le téléphone : onglets, menu
    // (montrerOnglet : l'onglet seul ; onglet : le geste de l'utilisateur — la page remonte en haut, et l'onglet est gardé
    // dans l'entrée d'historique de CET écran : un retour le rend, avec le défilement — revue S4,
    // ecrans-retour-etabli-telephone)
    function montrerOnglet(t) {
      bench.dataset.tab = t;
      document.querySelectorAll(".mtabs [data-onglet]").forEach((b) => {
        b.classList.toggle("on", b.dataset.onglet === t);
        b.setAttribute("aria-pressed", b.dataset.onglet === t ? "true" : "false");
      });
      fermerVolets();
      if (t === "dessin") image(() => { montrerChoisi($("#vues")); toile.vue(vueCourante); });
    }
    function onglet(t) {
      montrerOnglet(t);
      if (telephone.matches) scrollTo({ top: 0 });
      if (ONGLETS.includes(t) && typeof ctx.garderEtatEntree === "function") ctx.garderEtatEntree({ onglet: t });
    }
    const ongletEntree = ctx.etatEntree && ONGLETS.includes(ctx.etatEntree.onglet) ? ctx.etatEntree.onglet : null;
    if (ongletEntree && ongletEntree !== bench.dataset.tab) montrerOnglet(ongletEntree);
    document.addEventListener("click", (ev) => {
      const o = ev.target.closest("[data-onglet], [data-vers-onglet]");
      if (o) onglet(o.dataset.onglet || o.dataset.versOnglet);
    }, { signal });

    const menu = $("#mmenu"), menuBouton = $("#menu-m");
    function menuOuvert(on) {
      menu.hidden = !on;
      menuBouton.setAttribute("aria-expanded", on ? "true" : "false");
    }
    menuBouton.addEventListener("click", (ev) => { ev.stopPropagation(); menuOuvert(menu.hidden); }, { signal });
    document.addEventListener("click", (ev) => {
      if (menu.hidden || ev.target.closest("#menu-m")) return;
      // un geste ailleurs referme le menu ; un choix du menu aussi, après avoir agi (une étiquette « Ouvrir » ouvre le
      // choix du fichier APRÈS le clic : le menu ne disparaît qu'ensuite)
      if (!ev.target.closest("#mmenu")) menuOuvert(false);
      else if (ev.target.closest(".mi")) setTimeout(() => { if (!fini()) menuOuvert(false); });
    }, { signal });

    // -------------------------------------------------------------- la saisie
    // les menus et les cases partent à la sélection ; les champs de texte, en quittant le champ (ou Entrée) — et
    // seulement si leur valeur diffère de celle du moteur (defaultValue), même après un rafraîchissement. La valeur :
    // commun.valeurSaisie (la même que la page « Paramètres »)
    function valider(el) {
      const v = valeurSaisie(el);
      if (el.dataset.sorte === "nombre" || el.dataset.sorte === "entier") el.closest(".field").classList.toggle("erreur", !v.ok);
      if (!v.ok) { toast(motRefus(el, v), true); return; }
      envoyer("modifier", { chemin: el.dataset.chemin.split("/"), valeur: v.valeur });
    }
    $("#donnees").addEventListener("change", (ev) => {
      const f = ev.target.closest("input[type=file][data-chemin]");
      if (f) { lireFichier(f); return; }
      const el = ev.target.closest("select[data-chemin], input[type=checkbox][data-chemin]");
      if (el) valider(el);
    }, { signal });
    // (13/11/2026, le propriétaire : « si je clique sur un 0, je dois l'effacer ») un champ NUMÉRIQUE se VIDE quand on y
    // entre (commun.viderAuFocus : la même règle que la page « Paramètres ») ; une saisie en cours reprise après un calcul
    // (reprendreSaisie) n'est pas touchée.
    viderAuFocus($("#donnees"), { signal });
    $("#donnees").addEventListener("focusout", (ev) => {
      const el = ev.target.closest("input[data-chemin]:not([type=checkbox]):not([type=file]), textarea[data-chemin]");
      if (el && el.value !== el.defaultValue) valider(el);
    }, { signal });

    // un fichier choisi (essais de sol, relevés…) part au moteur comme TEXTE : { nom, texte } ; le moteur le lit
    async function lireFichier(f) {
      const fichier = f.files && f.files[0];
      if (!fichier) return;
      if (fichier.size > 2 * 1024 * 1024) { toast("Fichier trop gros (2 Mo au plus)", true); return; }
      const texte = await fichier.text();
      if (fini()) return;
      envoyer("modifier", { chemin: f.dataset.chemin.split("/"), valeur: { nom: fichier.name, texte } });
    }

    $("#donnees").addEventListener("keydown", (ev) => {
      // (Entrée valide un champ, même quand son texte est long et passe à la ligne : commun.texte_long)
      if (ev.key === "Enter" && ev.target.matches("input[data-chemin], .field.long > textarea")) { ev.preventDefault(); ev.target.blur(); }
    }, { signal });
    // (un texte d'une ligne reste d'une ligne, même collé : ses retours deviennent des espaces)
    $("#donnees").addEventListener("input", (ev) => {
      const z = ev.target;
      if (z.matches(".field.long > textarea") && /\n/.test(z.value)) z.value = z.value.replace(/\s*\n\s*/g, " ");
    }, { signal });
    // un TABLEAU collé (copié dans Excel : des tabulations ou plusieurs lignes) dans un champ qui porte data-coller part au
    // moteur EN UNE FOIS, au chemin data-coller (le « Générateur SAF » : les réactions P1 à P4, un jeu par ligne)
    // … et dans une ZONE de texte qui porte data-coller (l'essai de sol), le tableau collé part AUSSITÔT : la zone est
    // quittée pour nous — c'est en la quittant qu'un champ part, et sur un téléphone rien ne le dit ; le clavier, lui,
    // cache l'aperçu qui s'affiche dessous. Le collage se fait d'abord (ce qu'on ajoute à un texte déjà là est gardé).
    $("#donnees").addEventListener("paste", (ev) => {
      const texte = ev.clipboardData && ev.clipboardData.getData("text");
      const zone = ev.target.closest("textarea[data-coller]");
      if (zone) {
        if (texte && /[\t\n]/.test(texte.trim())) setTimeout(() => { if (zone.isConnected) zone.blur(); });
        return;
      }
      const el = ev.target.closest("input[data-coller]");
      if (!el || !texte || !/[\t\n]/.test(texte.trim())) return;
      ev.preventDefault();
      envoyer("modifier", { chemin: el.dataset.coller.split("/"), valeur: texte });
    }, { signal });
    // la LIGNE de l'élément ouvert, dans l'en-tête du panneau (colonne compacte) : son NOM est un champ — un clic, et on le
    // renomme ; Entrée valide, Échap rend l'ancien nom — ; la liste des éléments, copier, supprimer passent par agirElement
    if (ELT) {
      ELT.addEventListener("focusout", (ev) => {
        const el = ev.target.closest("input[data-chemin]");
        if (el && el.value !== el.defaultValue) {
          if (!el.value.trim()) { el.value = el.defaultValue; toast("Un nom ne peut pas être vide", true); return; }
          valider(el);
        }
      }, { signal });
      ELT.addEventListener("keydown", (ev) => {
        const el = ev.target.closest("input[data-chemin]");
        if (!el) return;
        if (ev.key === "Enter") el.blur();
        else if (ev.key === "Escape") { el.value = el.defaultValue; el.blur(); }
      }, { signal });
      ELT.addEventListener("click", (ev) => {
        if (agirElement(ev)) return;
        // (la dalle, 13/11/2026) le CADENAS de la ligne : un bouton à chemin, comme un segment des données (« verrou »)
        const b = ev.target.closest("button[data-chemin][data-valeur]");
        if (b && !b.disabled) envoyer("modifier", { chemin: b.dataset.chemin.split("/"), valeur: b.dataset.valeur });
      }, { signal });
    }
    // « Dans cette note » : supprimer, ouvrir, ajouter, copier un élément. Le bloc vient du cadre Données ; l'établi compact
    // le déplace dans la liste de gauche (js/compact.js) : les deux cadres répondent par cette même fonction.
    function agirElement(ev) {
      const sup = ev.target.closest("[data-supprimer]");
      if (sup) {
        ev.stopPropagation();
        if (confirm(sup.dataset.confirmer || "Supprimer cet élément de la note ?")) envoyer("supprimer", { index: +sup.dataset.supprimer });
        return true;
      }
      const act = ev.target.closest("[data-activer]");
      if (act) { if (!act.classList.contains("on")) envoyer("activer", { index: +act.dataset.activer }); return true; }
      if (ev.target.closest("[data-ajouter]")) { envoyer("ajouter"); return true; }
      // (établi compact) « Copier » dans le menu ⋯ d'un élément : CET élément, la copie s'insère après lui
      const dup = ev.target.closest("[data-dupliquer-index]");
      if (dup) { envoyer("dupliquer", { index: +dup.dataset.dupliquerIndex }); return true; }
      if (ev.target.closest("[data-dupliquer]")) { envoyer("dupliquer"); return true; }
      return false;
    }
    $("#donnees").addEventListener("click", (ev) => {
      const seg = ev.target.closest("button[data-chemin][data-valeur]");
      // (un segment allumé ne renvoie rien : il est déjà choisi ; une PUCE à bascule — data-bascule, les espacements admis
      //  de la dalle, 13/11/2026 — s'éteint d'un appui : elle part allumée ou non)
      if (seg) { if (segmentAEnvoyer(seg)) envoyer("modifier", { chemin: seg.dataset.chemin.split("/"), valeur: seg.dataset.valeur }); return; }
      const hd = ev.target.closest(".sechd[data-replier]");
      if (hd) {
        // un en-tête ouvre SA rubrique et referme les autres ; sur la rubrique ouverte, il la referme
        const s = hd.parentElement;
        const ouvre = !s.classList.contains("open");
        ouvrirSeule(ouvre ? s.dataset.sec : null);
        if (ouvre) suivreRubrique(s.dataset.sec);
        return;
      }
      // une PROPOSITION posée dans les données (« RHS 60×40×3 tient · Appliquer ») : elle se retient d'un appui
      const prop = ev.target.closest("button[data-choisir][data-nom]");
      if (prop) {
        ev.stopPropagation();
        envoyer("choisir", { role: prop.dataset.choisir, nom: prop.dataset.nom }).then((r) => r && toast(`${prop.dataset.nom} retenu`));
        return;
      }
      // le sélecteur d'armatures (« Proposer ») et « Renommer » d'un élément, posés dans les données
      const pk = ev.target.closest("[data-pk]");
      if (pk) { ev.stopPropagation(); ouvrirSelecteur(pk.dataset.pk, pk); return; }
      const rn = ev.target.closest("[data-renommer]");
      if (rn) {
        ev.stopPropagation();
        // (établi compact) le menu ⋯ d'une poutre qui n'est pas ouverte : elle s'ouvre d'abord, son nom se choisit ensuite
        const i = Number(rn.dataset.renommer);
        if (COMPACT && rn.closest(".et-pt") && Number.isInteger(i) && note.etat && i !== note.etat.actif) envoyer("activer", { index: i }).then((r) => { if (r) renommer(); });
        else renommer();
        return;
      }
      // les fiches de la bibliothèque (bloc « Justifications », api_web/fiches.py) : voir au centre, monter, descendre, retirer
      const vf = ev.target.closest("[data-vue-fiche]");
      if (vf) {
        ev.stopPropagation();
        choisirVue(vf.dataset.vueFiche);
        if (compact) compact.vueChoisie(vueCourante);
        if (telephone.matches) onglet("dessin");
        return;
      }
      const fa = ev.target.closest("[data-fiche-retirer],[data-fiche-monter],[data-fiche-descendre]");
      if (fa) {
        ev.stopPropagation();
        const quoi = fa.hasAttribute("data-fiche-retirer") ? "retirer" : fa.hasAttribute("data-fiche-monter") ? "monter" : "descendre";
        envoyer("fiches", { quoi, index: +fa.getAttribute(`data-fiche-${quoi}`) }).then((r) => { if (r && !r.message && quoi === "retirer") toast("Fiche retirée de la note"); });
        return;
      }
      agirElement(ev);
    }, { signal });

    // l'établi compact : le DESSIN amène à la rubrique d'une pièce. Elle s'ouvre, les autres se referment
    // (25/12/2026) le DESSIN suit la rubrique qu'on ouvre — par sa tête, ou depuis une pièce du dessin : le module nomme la
    // vue qui la montre (« vues_rubriques » : la fixation d'un garde-corps se règle devant la coupe de sa fixation)
    function suivreRubrique(cle) {
      const vue = cle && derniere && derniere.vues_rubriques ? derniere.vues_rubriques[cle] : null;
      if (vue && vue !== vueCourante) { choisirVue(vue); if (compact) compact.vueChoisie(vueCourante); }
    }
    function ouvrirRubrique(cle) {
      const zone = $("#donnees");
      ouvrirSeule(cle);
      suivreRubrique(cle);
      const s = zone.querySelector(`.sec[data-sec="${CSS.escape(cle)}"]`);
      if (s) image(() => s.scrollIntoView({ block: "nearest" }));
    }
    // le DESSIN amène au CHAMP d'une pièce (js/plan.js, data-plan-champ : le plat, un cordon, les efforts d'un assemblage) :
    // sa rubrique s'ouvre et les autres se referment, la colonne repliée se rouvre, au téléphone l'onglet Données vient
    // devant, le plein écran se quitte ; la ligne du champ vient sous les yeux et s'éclaire un instant (.et-vise). À la
    // SOURIS le champ prend le curseur ; au doigt, non — le clavier virtuel couvrirait l'écran avant qu'on ait choisi quoi
    // changer. Rend false quand le champ n'est pas dans les données (rien ne bouge).
    function allerAuChamp(chemin, souris = false) {
      const champ = $("#donnees").querySelector(`[data-chemin="${CSS.escape(chemin)}"]`);
      if (!champ) return false;
      toile.quitterPleinEcran();
      fermerVolets();
      if (compact) compact.deplierPoutre();
      if (telephone.matches) onglet("donnees");
      bench.classList.remove("sans-g");
      const rub = champ.closest(".sec[data-sec]");
      if (rub && !rub.classList.contains("open")) ouvrirRubrique(rub.dataset.sec);
      const ligne = champ.closest(".row, .row2, .lit, .secard, .et-cible") || champ;
      image(() => {
        ligne.scrollIntoView({ block: "center" });
        $("#donnees").querySelectorAll(".et-vise").forEach((x) => x.classList.remove("et-vise"));
        ligne.classList.add("et-vise");
        setTimeout(() => ligne.classList.remove("et-vise"), 2200);
        if (souris && typeof champ.focus === "function" && !champ.disabled) {
          champ.focus({ preventScroll: true });
          if (typeof champ.select === "function") champ.select();
        }
      });
      return true;
    }
    // « Renommer » l'élément ouvert : son champ « Nom », choisi — sur la ligne de l'élément dans l'arborescence (établi
    // compact), dans la tête des RÉSULTATS (colonne de gauche compacte : au téléphone l'onglet Résultat s'ouvre, au PC la
    // colonne repliée se rouvre), dans sa rubrique ailleurs (qui s'ouvre alors)
    function renommer() {
      if (compact) compact.deplierPoutre();
      // (colonne compacte : le nom est dans la ligne de l'élément, en tête du panneau — au téléphone, l'onglet Données)
      if (ELT && $('input[data-chemin="nom"]', ELT)) {
        if (telephone.matches) onglet("donnees");
        bench.classList.remove("sans-g");
        const n = $('input[data-chemin="nom"]', ELT);
        n.focus();
        n.select();
        return;
      }
      const champ = $('#donnees input[data-chemin="nom"]');
      if (!champ) return;
      const rub = champ.closest(".sec[data-sec]");
      if (rub) ouvrirRubrique(rub.dataset.sec);
      champ.focus();
      champ.select();
    }

    // -------------------------------------------------------------- les volets : calcul détaillé et sélecteur
    function fermerVolets() {
      bench.querySelectorAll(".flyout.on").forEach((f) => f.classList.remove("on"));
      bench.querySelectorAll(".el.sel").forEach((e) => e.classList.remove("sel"));
      bench.classList.remove("fly");
      document.documentElement.classList.remove("volet-ouvert");
    }

    function ouvrir(id, ancre, garder = false) {
      if (!garder) fermerVolets();
      const f = document.getElementById(id);
      if (!f) return;
      f.classList.add("on");
      // au téléphone, le volet monte du bas, par-dessus l'onglet ouvert ; le fond s'assombrit et ne défile plus
      bench.classList.add("fly");
      document.documentElement.classList.toggle("volet-ouvert", telephone.matches);
      if (ancre && ancre.classList.contains("el")) ancre.classList.add("sel");
      // (27/12/2026, réunion de l'étape 5 — le harnais a TROUVÉ) la fenêtre est placée AVANT que ses textes ne se replient
      // (js/lignes.js passe à l'image suivante) : la ligne du bas du sélecteur du bois prenait une ligne de plus, et la fenêtre
      // sortait de l'écran de 7 px. Sa hauteur est donc BORNÉE à la place qui reste sous elle : c'est la liste qui cède
      f.style.maxHeight = "";
      if (ancre && !f.classList.contains("calcul") && !telephone.matches) {
        const b = bench.getBoundingClientRect(), a = ancre.getBoundingClientRect();
        const haut = Math.max(10, Math.min(a.top - b.top - 12, b.height - f.offsetHeight - 10));
        f.style.top = haut + "px";
        f.style.maxHeight = Math.max(120, b.height - haut - 10) + "px";
      }
      const l = f.querySelector(".pk-list");
      if (l) {
        // (la rangée du début, à sa place : un nom sur deux lignes en fait de hauteurs différentes)
        const r = l.querySelectorAll(".pk-row")[+f.dataset.debut || 0];
        l.scrollTop = r ? r.offsetTop - l.offsetTop : 0;
      }
    }

    const filtres = {};   // les familles cochées de chaque sélecteur, gardées pendant la session
    async function ouvrirSelecteur(role, ancre) {
      const f = filtres[role] || {};
      const r = await envoyer("selecteur", { role, familles: f.familles || null, froid: f.froid ?? true });
      if (!r || fini()) return;
      const ancien = document.getElementById(`pk-${role}`);
      if (ancien) ancien.remove();
      $("#volets").insertAdjacentHTML("beforeend", r.html);
      ouvrir(`pk-${role}`, ancre);
    }

    // (une ligne du dessin qui ouvre SA fenêtre : le prix d'un poste du « Prix des grues », sa source et son année)
    $("#stage").addEventListener("click", (ev) => {
      const c = ev.target.closest("[data-calcul]");
      if (c) { ev.stopPropagation(); ouvrir(`ck-${c.dataset.calcul}`, c); }
    }, { signal });
    $("#resultat").addEventListener("click", (ev) => {
      const pk = ev.target.closest(".prof[data-pk]");
      if (pk) { ev.stopPropagation(); ouvrirSelecteur(pk.dataset.pk, pk.closest(".el") || pk); return; }
      // (25/12/2026) « ce qui tiendrait », sous la ligne d'une pièce qui ne tient pas : la proposition se retient d'un appui
      const prop = ev.target.closest("button[data-choisir][data-nom]");
      if (prop) {
        ev.stopPropagation();
        envoyer("choisir", { role: prop.dataset.choisir, nom: prop.dataset.nom }).then((r) => r && toast(`${prop.dataset.nom} retenu`));
        return;
      }
      const c = ev.target.closest("[data-calcul]");
      if (c) { ev.stopPropagation(); ouvrir(`ck-${c.dataset.calcul}`, c); }
    }, { signal });

    $("#volets").addEventListener("click", (ev) => {
      ev.stopPropagation();
      if (ev.target.closest("[data-fermer]")) { fermerVolets(); return; }
      const picker = ev.target.closest(".picker");
      const ligne = ev.target.closest(".pk-row[data-choix]");
      if (ligne && picker) {
        const role = picker.dataset.pk;
        fermerVolets();
        if (!ligne.classList.contains("cur")) envoyer("choisir", { role, nom: ligne.dataset.choix }).then((r) => r && toast(`${ligne.dataset.choix} retenu`));
        return;
      }
      const chip = ev.target.closest(".fchip");
      if (chip && picker) {
        const role = picker.dataset.pk;
        const f = filtres[role] || (filtres[role] = {});
        const on = [...picker.querySelectorAll(".fchip[data-famille].on")].map((c) => c.dataset.famille);
        if (chip.dataset.famille) {
          const k = chip.dataset.famille;
          f.familles = on.includes(k) ? on.filter((x) => x !== k) : [...on, k];
          if (!f.familles.length) { toast("Garder au moins une famille", true); f.familles = on; return; }
        } else if (chip.dataset.froid) {
          f.familles = on;
          f.froid = !chip.classList.contains("on");
        }
        ouvrirSelecteur(role, $(`#resultat .prof[data-pk="${CSS.escape(role)}"]`)?.closest(".el") || $(`#donnees [data-pk="${CSS.escape(role)}"]`));
      }
    }, { signal });

    $("#volets").addEventListener("mouseover", (ev) => {
      const r = ev.target.closest(".pk-row");
      if (!r) return;
      const p = r.closest(".picker").querySelector(".pk-prop");
      if (p) p.innerHTML = r.dataset.prop || "";
    }, { signal });

    // au toucher, pas de survol : le premier appui sur une ligne du sélecteur montre ses propriétés… et la choisit ; on
    // montre donc les propriétés dès que le doigt se pose
    $("#volets").addEventListener("pointerdown", (ev) => {
      const r = ev.target.closest(".pk-row");
      if (!r || ev.pointerType === "mouse") return;
      const p = r.closest(".picker").querySelector(".pk-prop");
      if (p) p.innerHTML = r.dataset.prop || "";
    }, { signal });

    // une aide ⓘ : à la souris, son texte au survol (title) ; au DOIGT, le survol n'existe pas — un appui l'ouvre dans une
    // bulle près de l'icône (R1 : l'explication se lit sur les trois formats, y compris celles rangées dans ⓘ pour condenser
    // les données) ; un second appui, un appui ailleurs, Échap ou un défilement la ferment. Au doigt, l'icône (13 px) est
    // une cible trop petite : le LIBELLÉ du champ qui la porte l'ouvre aussi (une zone d'appui agrandie autour de l'icône
    // débordait de sa boîte — le harnais « formats » la voyait, à raison, comme un nom coupé)
    const bulle = document.createElement("div");
    bulle.className = "aide-bulle";
    bulle.setAttribute("role", "tooltip");
    bulle.hidden = true;
    document.body.appendChild(bulle);
    let aideOuverte = null;
    let pointeur = "mouse";
    document.addEventListener("pointerdown", (ev) => { pointeur = ev.pointerType || "mouse"; }, { capture: true, signal });
    function fermerAide() { bulle.hidden = true; aideOuverte = null; }
    document.addEventListener("click", (ev) => {
      let a = ev.target.closest(".aide[title]");
      if (!a && pointeur !== "mouse") {
        // (un libellé qui contient son champ le choisit, comme avant : seul un libellé sans contrôle ouvre l'aide)
        const l = ev.target.closest("label");
        if (l && !l.querySelector("input, select, textarea, button")) a = l.querySelector(".aide[title]");
      }
      if (!a) { if (aideOuverte && !ev.target.closest(".aide-bulle")) fermerAide(); return; }
      ev.preventDefault();
      ev.stopPropagation();
      if (aideOuverte === a) { fermerAide(); return; }
      bulle.innerHTML = composer(a.title);      // (« f_yd = f_yk / γ_s » : ses symboles comme l'écran)
      bulle.style.left = "0px";
      bulle.style.top = "0px";
      bulle.hidden = false;
      const r = a.getBoundingClientRect(), bw = bulle.offsetWidth, bh = bulle.offsetHeight;
      bulle.style.left = `${Math.round(Math.min(Math.max(8, r.left + r.width / 2 - bw / 2), innerWidth - bw - 8))}px`;
      bulle.style.top = `${Math.round(r.bottom + 6 + bh > innerHeight - 8 ? Math.max(8, r.top - bh - 6) : r.bottom + 6)}px`;
      aideOuverte = a;
    }, { capture: true, signal });
    document.addEventListener("scroll", () => { if (aideOuverte) fermerAide(); }, { capture: true, signal });

    document.addEventListener("click", (ev) => { if (!ev.target.closest(".flyout,[data-pk],[data-calcul]")) fermerVolets(); }, { signal });
    document.addEventListener("keydown", (ev) => { if (ev.key === "Escape") { fermerVolets(); menuOuvert(false); fermerAide(); } }, { signal });
    bench.querySelectorAll("[data-coll]").forEach((b) => b.addEventListener("click", () => {
      bench.classList.toggle(b.dataset.coll === "g" ? "sans-g" : "sans-d");
      image(() => toile.vue(vueCourante));
    }, { signal }));

    // -------------------------------------------------------------- un fichier propre au module (export JSON…)
    // Le module pose dans ses fragments <button data-telecharger="<quoi>"> ; le moteur rend le fichier
    // ({"fichier": {"nom", "type", "texte"}}) et le navigateur l'enregistre sous ce nom, nettoyé (commun.js).
    // ``avecNote`` (le bouton porte data-avec-note) : le fichier CONTIENT la note PDF (l'export du « Générateur SAF » : les
    // SAF et la note dans une archive) — le paquet de la note se charge, comme pour « note_pdf »
    // ``apres`` (le bouton porte data-apres="<chemin>") : le fichier rendu, le moteur est prévenu (envoyer « modifier » à ce
    // chemin) — le « Générateur SAF » coche ainsi l'étape « SAF » ou « Note » de sa ligne d'étapes (lot 5, § 1) ;
    // ``annexes`` : des PDF choisis sur l'appareil ({nom, base64}), joints à la note (« Joindre les notes SCIA »)
    async function telechargerFichier(quoi, avecNote = false, apres = "", annexes = null) {
      occupe(1);
      // la note PDF : la première se prépare quelques secondes (le paquet de la note se charge), on le dit
      if (quoi === "note_pdf") toast("Préparation de la note de calcul PDF…");
      else if (avecNote) toast("Préparation de l'export…");
      try {
        // le nom, le chantier, l'indice de la note : la page de garde d'une note PDF (un module qui ne les attend pas les ignore)
        const infos = { nom: note.nom || "", chantier: note.chantier || "", indice: note.indice || "A", date: new Date().toLocaleDateString("fr-BE") };
        if (annexes) infos.annexes = annexes;
        let r;
        try {
          r = await client.demander(() => ({ module: MODULE, action: "telecharger", etat: note.etat, quoi, infos, ...(CARNET ? { carnet: CN.lire(MODULE) } : {}) }),
            { note: quoi === "note_pdf" || avecNote });
        } catch (e) { if (e && e.name === "EcranFerme") return; throw e; }
        if (fini()) return;   // l'écran s'est fermé : le fichier ne part pas (le corps est celui de l'écran suivant)
        const f = r && r.ok ? r.fichier : null;
        if (!f || typeof f.nom !== "string" || (typeof f.texte !== "string" && typeof f.base64 !== "string")) {
          toast(`Téléchargement refusé : ${(r && !r.ok && r.erreur) || "le moteur n'a pas rendu de fichier"}`, true);
          if (r && r.trace) console.error(r.trace);
          return;
        }
        toast(`${telecharger(f.nom, f.base64 ? { base64: f.base64 } : f.texte, f.type || "application/octet-stream")} téléchargé`);
        if (typeof r.avis === "string") toast(r.avis);
        if (apres) envoyer("modifier", { chemin: apres.split("/"), valeur: "1" });
      } finally { occupe(-1); }
    }
    // « Joindre les notes SCIA » (data-joindre="<quoi>") : des PDF choisis sur l'appareil, lus en base 64, partent avec la
    // demande du fichier ; rien n'est gardé dans la note (le fichier choisi ne voyage qu'une fois)
    async function joindrePdf(b) {
      const choix = document.createElement("input");
      choix.type = "file"; choix.accept = ".pdf,application/pdf"; choix.multiple = true;
      choix.addEventListener("change", async () => {
        const fichiers = [...(choix.files || [])];
        if (!fichiers.length) return;
        if (fichiers.reduce((t, f) => t + f.size, 0) > 12 * 1024 * 1024) { toast("Notes SCIA trop lourdes (12 Mo au plus)", true); return; }
        const lus = [];
        for (const f of fichiers) {
          const o = new Uint8Array(await f.arrayBuffer());
          let bin = "";
          for (let i = 0; i < o.length; i += 0x8000) bin += String.fromCharCode.apply(null, o.subarray(i, i + 0x8000));
          lus.push({ nom: f.name, base64: btoa(bin) });
        }
        if (fini()) return;
        telechargerFichier(b.dataset.joindre, false, b.dataset.apres || "", lus);
      }, { once: true, signal });
      choix.click();
    }
    // à la capture : les volets arrêtent la propagation de leurs clics
    bench.addEventListener("click", (ev) => {
      const b = ev.target.closest("[data-telecharger]");
      if (!b) return;
      ev.preventDefault();
      ev.stopPropagation();
      if (b.disabled) return;
      telechargerFichier(b.dataset.telecharger, b.dataset.avecNote === "1", b.dataset.apres || "");
    }, { capture: true, signal });
    bench.addEventListener("click", (ev) => {
      const b = ev.target.closest("[data-joindre]");
      if (!b) return;
      ev.preventDefault();
      ev.stopPropagation();
      if (!b.disabled) joindrePdf(b);
    }, { capture: true, signal });

    // -------------------------------------------------------------- les PLANS d'un ouvrage, en PDF (le moteur de RBAR)
    // Le module pose <button data-plans data-ouvrage="<quoi>" data-nom="<nom du PDF>"> : le moteur Python rend le fichier
    // « rbar.ouvrage » (action « telecharger » de ce quoi — le même que « DWG pour AutoCAD ») et le moteur de RBAR
    // (js/plans.js) en fait UN PDF, une page par feuille, enregistré sous ce nom. Un refus, de l'un ou de l'autre, est dit
    // tel quel ; la durée aussi — mesurée sur l'appareil même (RBAR la demande pour la tablette et le téléphone).
    // Ce que l'écran DIT pendant un plan : un message TENU (il ne s'efface pas seul) qui dit l'étape — l'écriture du fichier,
    // le chargement du moteur de RBAR (les Mo reçus, redits chaque seconde par le travailleur), le dessin des feuilles —
    // jusqu'au message final (le fichier et sa durée, ou le refus) ; « Calcul… » tourne à côté. Au poste de contrôle, le
    // premier plan vient en 6 s ; sur une tablette, bien plus lentement — et le message de 2,6 s laissait ensuite l'écran
    // muet : le propriétaire a attendu 30 s sans savoir si le plan venait (12/11/2026). Aucune minuterie : l'écran fermé
    // pendant le plan, le message tenu s'en va avec lui (le moteur finit son calcul, rien n'est enregistré). L'échec reste
    // 20 s à l'écran : il se lit en entier et se rapporte — avec le DIAGNOSTIC que RBAR demande (js/plans.js : l'étape et
    // depuis quand, les Mo reçus, la page cachée, l'appareil). Pendant le plan, l'écran est gardé allumé et la page qui
    // passe en arrière-plan est notée : Android GÈLE un onglet caché, et son travailleur avec lui, sans rien lever.
    const secondes = (ms) => (ms / 1000).toFixed(1).replace(".", ",");
    async function faireUnPlan(b) {
      occupe(1);
      const debut = performance.now();
      let tenu = "";
      const ou = { etape: "fichier", mo: null, depuis: debut, cachee: document.hidden };
      const dire = (e) => {
        if (e.etape !== ou.etape) ou.depuis = performance.now();
        ou.etape = e.etape;
        if (Number.isFinite(e.mo)) ou.mo = e.mo;
        if (fini()) return;
        tenu = `Plans en cours — ${ETAPES_PLAN[e.etape] || e.etape}`
          + (e.etape === "chargement" && e.mo ? ` (${String(e.mo).replace(".", ",")} Mo reçus)` : "") + "…";
        toast(tenu, false, Infinity);
      };
      const lacher = () => retirerToast(tenu);
      signal.addEventListener("abort", lacher, { once: true });
      const noterCachee = () => { if (document.hidden) ou.cachee = true; };
      document.addEventListener("visibilitychange", noterCachee, { signal });
      const relacherEcran = garderEcranAllume();
      const cacheeDit = () => (ou.cachee ? " — la page a été cachée pendant le calcul" : "");
      dire({ etape: "fichier" });
      try {
        const infos = { nom: note.nom || "", chantier: note.chantier || "", indice: note.indice || "A", date: new Date().toLocaleDateString("fr-BE") };
        let r;
        try {
          r = await client.demander(() => ({ module: MODULE, action: "telecharger", etat: note.etat, quoi: b.dataset.ouvrage, infos }));
        } catch (e) { if (e && e.name === "EcranFerme") return; throw e; }
        if (fini()) return;
        const f = r && r.ok ? r.fichier : null;
        if (!f || typeof f.texte !== "string") {
          toast(`Plans refusés : ${(r && !r.ok && r.erreur) || "le moteur n'a pas rendu le fichier de l'ouvrage"}`, true);
          return;
        }
        const p = await plansPdf(f.texte, f.nom, { suivre: dire });
        if (fini()) return;
        if (!p.rapport || !p.rapport.ok) {
          toast(`Plans refusés par RBAR : ${(p.rapport && p.rapport.refus) || "sans raison donnée"}`, true);
          return;
        }
        const pdf = Array.isArray(p.pdfs) && p.pdfs.length === 1 ? p.pdfs[0] : null;
        if (!pdf) { toast(`RBAR n'a pas rendu un seul PDF des plans (${Array.isArray(p.pdfs) ? p.pdfs.length : 0} fichier(s))`, true); return; }
        // (l'heure dans le nom : chaque export a le sien — js/plans.js, horodatage)
        const nom = telecharger(`${b.dataset.nom || pdf.nom} - ${horodatage()}.pdf`, pdf.octets, "application/pdf");
        // les FEUILLES du fichier, comptées par plan (le compte rendu de RBAR : une page par feuille) — un plan peut en
        // demander plusieurs (la note neuve : coffrage 2, armatures 3) ; le 12/11/2026, une ligne par plan n'enregistrait que
        // la PREMIÈRE feuille de chacun, et rien ne le disait
        const feuilles = Array.isArray(p.rapport.feuilles) ? p.rapport.feuilles : [];
        const parPlan = new Map();
        for (const x of feuilles) parPlan.set(x.plan, (parPlan.get(x.plan) || 0) + 1);
        const quoi = `${feuilles.length} feuille${feuilles.length > 1 ? "s" : ""}`
          + (parPlan.size ? ` (${[...parPlan].map(([k, v]) => `${k} ${v}`).join(", ")})` : "");
        // la durée, et d'où elle vient quand ce clic a fait le calcul : le moteur prêt (depuis l'ouverture du menu), le dessin
        const detail = p.reutilise || !Number.isFinite(p.calcul_ms) ? ""
          : " — " + (p.chargement_ms > 100 && Number.isFinite(p.pret_ms) ? `moteur prêt en ${secondes(p.pret_ms)} s, ` : "") + `dessin ${secondes(p.calcul_ms)} s`;
        const notes = p.rapport.notes || [];
        // ce que RBAR CHANGE à la note sans le noter : depuis 0.4.43, au croisement, la cage de la poutre qui traverse passe
        // entre les lits de la poutre porteuse — son enrobage est RELEVÉ (note neuve : 61 et 65 mm au lieu de 40), alors que
        // la note calcule la hauteur utile avec l'enrobage saisi. RBAR le dit dans ses messages, pas dans ses notes : la
        // ligne est dite ici, tenue 15 s, à chaque plan (question Q13 au propriétaire, FONDATIONS_GRUE_OUVRAGE.md § 5).
        // (« cage emboîtée », « croisement à vérifier » : COPIES des mots de RBAR 0.4.43 — le harnais « exporter » les lit
        //  sur la note neuve et rougit s'ils changent)
        const remarques = (p.rapport.messages || []).filter((m) => /cage emboîtée|croisement à vérifier/i.test(m));
        toast(`${nom} téléchargé : ${quoi} en ${secondes(performance.now() - debut)} s${detail}${cacheeDit()}`
          + (notes.length ? ` — RBAR note : ${notes.join(" ; ")}` : "")
          + (remarques.length ? ` — RBAR : ${remarques.join(" ; ")}` : ""), false, notes.length || remarques.length ? 15000 : 0);
      } catch (e) {
        toast(`Plans : ${(e && e.message) || e} — ${diagnosticPlans({ ...ou, depuis_ms: performance.now() - ou.depuis })}`, true, 20000);
      } finally {
        relacherEcran();
        document.removeEventListener("visibilitychange", noterCachee);
        signal.removeEventListener("abort", lacher);
        if (fini()) lacher();
        occupe(-1);
      }
    }
    bench.addEventListener("click", (ev) => {
      const b = ev.target.closest("[data-plans]");
      if (b) {
        ev.preventDefault();
        ev.stopPropagation();
        if (!b.disabled) faireUnPlan(b);
        return;
      }
      // le menu qui propose des plans s'ouvre : le moteur de RBAR se charge déjà (≈ 2 s de gagnées sur le premier plan)
      const m = ev.target.closest("[data-menu]");
      if (m && m.parentElement && m.parentElement.querySelector("[data-plans]:not([disabled])")) prechaufferPlans();
    }, { capture: true, signal });

    // -------------------------------------------------------------- envoyer l'élément ouvert à un autre module
    // Le module pose <button data-transmettre="<clé du module de destination>"> (« Détailler dans Taux d'armature »
    // d'une poutre) ; le moteur rend la note à créer ({"note": {"module", "nom", "etat"}}, l'état relu par le module de
    // destination). L'écran la crée — même chantier, même dossier — et l'ouvre. La note d'ici n'est pas touchée.
    async function transmettre(vers) {
      occupe(1);
      try {
        let r;
        try {
          r = await client.demander(() => ({ module: MODULE, action: "transmettre", etat: note.etat, vers, date: new Date().toLocaleDateString("fr-BE") }));
        } catch (e) { if (e && e.name === "EcranFerme") return; throw e; }
        if (fini()) return;
        const x = r && r.ok ? r.note : null;
        if (!x || typeof x.module !== "string" || !Object.hasOwn(N.MODULES, x.module) || !x.etat || typeof x.etat !== "object") {
          toast(`Envoi refusé : ${(r && !r.ok && r.erreur) || "le moteur n'a pas rendu de note"}`, true);
          if (r && r.trace) console.error(r.trace);
          return;
        }
        const n = N.nouvelle({ module: x.module, nom: typeof x.nom === "string" ? x.nom : "", chantier: note.chantier || "", dossier: note.dossier || "" });
        n.etat = x.etat;
        if (!N.ecrire(n)) { toast("La note n'a pas pu être créée dans ce navigateur : rien n'est envoyé", true); return; }
        ctx.naviguer(`${N.pageDe(n.module)}?note=${encodeURIComponent(n.id)}`);
      } finally { occupe(-1); }
    }
    // à la capture, comme les téléchargements : les volets arrêtent la propagation de leurs clics
    bench.addEventListener("click", (ev) => {
      const b = ev.target.closest("[data-transmettre]");
      if (!b || b.disabled || b.getAttribute("aria-disabled") === "true") return;
      ev.preventDefault();
      ev.stopPropagation();
      transmettre(b.dataset.transmettre);
    }, { capture: true, signal });

    // -------------------------------------------------------------- la météo du lieu (Open-Meteo), à la demande
    // Le module pose <button data-meteo="<plan>" data-meteo-chemin="…"> (commun.bouton_meteo) : le PLAN vient du moteur ;
    // js/meteo.js fait les appels vers Open-Meteo et rend les réponses BRUTES, qui partent au module (« modifier » sur le
    // chemin du bouton). Le module les lit, les garde dans la note, et le calcul se fait hors ligne. Une seule récupération à
    // la fois ; pendant ce temps, le bouton dit « Récupération de la météo… ». L'écran qui se ferme l'ANNULE (le signal du
    // montage) : sans message, sans requête au moteur.
    function marquerMeteo() {
      document.querySelectorAll("#donnees [data-meteo]").forEach((b) => {
        const attend = !!meteoEnCours && b.dataset.meteoChemin === meteoEnCours;
        b.classList.toggle("attente", attend);
        if (attend) {
          if (b.dataset.etaitGrise === undefined) b.dataset.etaitGrise = b.disabled ? "1" : "";
          b.disabled = true;
          b.setAttribute("aria-busy", "true");
          const t = b.querySelector("span");
          if (t) { t.dataset.libelle = t.dataset.libelle || t.textContent; t.textContent = "Récupération de la météo…"; }
        }
      });
    }

    async function importerMeteo(b) {
      if (meteoEnCours) return;
      let plan = null;
      try { plan = JSON.parse(b.dataset.meteo); } catch (e) { /* le plan illisible est refusé par recupererMeteo */ }
      const chemin = b.dataset.meteoChemin || "";
      meteoEnCours = chemin;
      marquerMeteo();
      occupe(0);
      try {
        const r = await recupererMeteo(plan, { signal });
        if (fini() || r.annule) return;
        if (!r.ok) { toast(r.erreur, true); return; }
        const rep = await envoyer("modifier", { chemin: chemin.split("/"), valeur: r.valeur });
        if (fini()) return;
        if (rep && !rep.message) toast("Météo récupérée : la note garde les températures, le calcul se fait hors ligne.");
      } catch (e) {
        if (!fini()) toast(`La météo n'a pas pu être récupérée : ${e.message}`, true);
      } finally {
        meteoEnCours = null;
        if (!fini()) {
          // le bouton revient à lui-même (le cadre Données a pu être refait entre-temps : chaque bouton retrouve son libellé)
          document.querySelectorAll("#donnees [data-meteo].attente").forEach((x) => {
            x.classList.remove("attente");
            x.removeAttribute("aria-busy");
            x.disabled = x.dataset.etaitGrise === "1";
            delete x.dataset.etaitGrise;
            const t = x.querySelector("span");
            if (t && t.dataset.libelle) t.textContent = t.dataset.libelle;
          });
          occupe(0);
        }
      }
    }
    // à la capture, comme « télécharger » : rien d'autre ne réagit à ce clic
    bench.addEventListener("click", (ev) => {
      const b = ev.target.closest("[data-meteo]");
      if (!b) return;
      ev.preventDefault();
      ev.stopPropagation();
      if (!b.disabled) importerMeteo(b);
    }, { capture: true, signal });

    // -------------------------------------------------------------- la bibliothèque de la note (js/biblio_note.js)
    // (le panneau n'existe que pour un module dont la famille a une bibliothèque : construire.compact ; ses lectures passent
    // par le client de l'écran)
    const bibliotheque = cablerPanneauBibliotheque({ module: MODULE, note: () => note, moteur: client, envoyer, signal,
      avant: () => { fermerVolets(); menuOuvert(false); } });

    // -------------------------------------------------------------- fichier, impression, bibliothèque
    document.addEventListener("click", (ev) => {
      const a = ev.target.closest("[data-action]");
      if (!a) return;
      if (a.dataset.action === "exporter") N.exporter(note);
      else if (a.dataset.action === "imprimer") window.print();
      else if (a.dataset.action === "bibliotheque") bibliotheque.ouvrir(a);
      else if (a.dataset.action === "pdf") {
        if (NOTE_PDF) telechargerFichier("note_pdf");
        else toast("La note PDF arrive bientôt sur le site ; elle reste dans Streamlit.");
      }
    }, { signal });
    $("#ouvrir").addEventListener("change", async (ev) => {
      const f = ev.target.files[0];
      if (!f) return;
      try {
        const n = await N.importer(f);
        ctx.naviguer(`${N.pageDe(n.module)}?note=${n.id}`);
      } catch (e) { if (!fini()) toast(`Import impossible : ${e.message}`, true); }
    }, { signal });

    // -------------------------------------------------------------- démarrage
    // L'action du premier calcul se décide AVANT de peindre quoi que ce soit : « nouveau » pour un calcul neuf (sans
    // état : depuis sa carte, « Nouvelle note », une note absente), « calculer » pour une note rouverte.
    const premiere = note.etat ? "calculer" : "nouveau";
    // (lot 6) le GABARIT DU BUREAU (js/gabarit.js, la page « Paramètres ») : une note NEUVE reçoit les options que
    // l'administrateur a fixées pour ce module — le moteur les écrit et les contrôle (api_web/gabarit.py) ; l'APERÇU, calculé
    // aux valeurs d'usine, n'est pas montré quand un gabarit s'applique (il différerait de la première réponse)
    const gabarit = premiere === "nouveau" ? GB.lire(MODULE) : null;
    if (note.etat) montrerRouverte();
    else if (ctx.moteur.etat !== "pret" && !gabarit) apercu();
    (async () => {
      try {
        await ctx.moteur.pret;
        if (phrasePrete) await phrasePrete;
        if (fini()) return;
        const r = await envoyer(premiere, gabarit ? { gabarit } : {});
        if (fini()) return;
        marquer("reponse1_appliquee");
        if (!r) throw Object.assign(new Error((dernierRefus && dernierRefus.erreur) || "le premier calcul a échoué"), { refus: !!dernierRefus && !dernierRefus.mort });
        bandeau.retirer();
        lecture.lever();
        hote.dataset.ecran = "pret";
        ctx.annoncer("prêt");
        // le défilement d'un retour (ou d'une avance) : rendu quand le contenu qui donne sa hauteur à la page est là — au
        // téléphone, la page entière défile, et à l'image suivante du montage elle n'avait encore que son squelette
        // (revue S4, ecrans-retour-etabli-telephone) ; l'application le rend elle-même à 1,5 s si on ne l'a pas fait
        image(() => { if (typeof ctx.rendreDefilement === "function") ctx.rendreDefilement(); });
        // la sonde : deux images plus tard, le navigateur a peint le premier résultat
        if (SONDE) requestAnimationFrame(() => requestAnimationFrame(() => marquer("premier_rendu")));
      } catch (e) {
        if (fini()) return;
        hote.dataset.ecran = "erreur";
        // le moteur a démarré mais refuse CE calcul (une note abîmée, d'un moteur plus ancien) ; sinon le démarrage a raté
        // — une erreur nommée de version se dit seule (commun.texteEchecDemarrage)
        const raison = e && e.refus
          ? `Le calcul n'a pas pu démarrer : le moteur a refusé ${note.etat ? "cette note" : "ce calcul"} (${String(e.message).replace(/[.\s]+$/, "")}).`
          : texteEchecDemarrage(e, ctx.moteur);
        bandeau.erreur(raison);
        // ce qui marche sans le moteur redevient actif (exporter la note telle qu'enregistrée, imprimer), aux trois formats ;
        // pas les champs, ni la note PDF, ni « ranger » (revue S4, ecrans-erreur-export)
        lecture.rendre(ACTIONS_SANS_MOTEUR);
        ctx.annoncer(raison);
      }
    })();

    // l'aperçu : lu avec l'empreinte que le manifeste donne (?v=), peint s'il arrive avant la première réponse
    async function apercu() {
      try {
        const man = await lireManifeste();
        const v = man && man.apercus && man.apercus[MODULE];
        if (!v || fini() || hote.dataset.ecran !== "demarrage") return;
        const rep = await fetch(new URL(`../moteur/apercus/${MODULE}.json?v=${encodeURIComponent(v)}`, import.meta.url));
        if (!rep.ok) return;
        const r = await rep.json();
        if (fini() || hote.dataset.ecran !== "demarrage" || !r || !r.ok) return;
        peindreApercu(r);
        lecture.reposer();
        hote.dataset.ecran = "apercu";
      } catch (e) { /* sans aperçu, l'écran attend la première réponse */ }
    }
  }
}
