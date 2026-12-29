# -*- coding: utf-8 -*-
"""Le document d'un PROJET d'assemblages, ses PIÈCES COMMUNES : la garde et son sommaire (``garde``,
``lignes_sommaire``, ``ligne_recap_sommaire``), le RÉCAPITULATIF (``_recap`` : une ligne par assemblage — profilés,
efforts, taux maximal, vérification dimensionnante, état ; ``pages_recap``), le papier (``papier``) et ce que
chaque note reçoit (``infos_note``, ``etat_de``, ``titre_de``, ``mode_de``).

L'ASSEMBLEUR du document est la note du site, ``api_web/note_assemblages.document`` : il dessine la garde et le
récapitulatif avec ces pièces, y joint la note de chaque assemblage, pose un signet par partie. Jusqu'au 27/12/2026 ce
fichier portait aussi l'assembleur de l'écran Streamlit (``generer_rapport``, ``notes``) : il est parti avec les écrans.

La garde est celle du gabarit des notes acier (``garde`` : ``acier/note_a3/document.garde``) : le bandeau, le
cartouche et le sommaire des notes Poutre / Dalle, sans la légende des couleurs (son sommaire n'a pas de pastille) ;
les numéros de page sont calculés sur les notes réellement produites (c'est le PDF qui fait foi), et le sommaire
continue sur une deuxième page de garde au-delà de onze lignes.

Le PAPIER (décision du propriétaire du 10/12/2026, ``acier/assemblages/note_a3.py``) : le document est ENTIER en A3
paysage — garde, sommaire, récapitulatif (``papier``), la note A3 de chaque assemblage. Les huit types ont leur note
A3 depuis le lot NA3 (12/12/2026) ; la branche de l'ancien format (garde et récapitulatif A4 portrait, notes A4
paysage), qu'aucun type ne prenait plus, est retirée le 29/12/2026 (migration vers le seul site, étape 5).
"""
from datetime import datetime

from acier import registre
from acier import projet as modele
from acier.note_a3 import recapitulatif as RC

TITRE = "Assemblages métalliques"
BUREAU = "Bureau d'Études Valens · Note de calcul"
LEGENDE = ("Vert : vérifié   ·   Ocre : vérifié sous réserve des alertes, ou à vérifier   ·   "
           "Rouge : non vérifié ou calcul impossible")
# « av » : à vérifier — un contrôle hors périmètre au-delà de 100 % (pied de poteau, brief v12 § 19.1 point 4)
ETATS = {"ok": "Vérifié", "att": "Sous réserve", "av": "À vérifier", "ko": "Non vérifié", "err": "Calcul impossible"}
CAP_RECAP = RC.PAR_PAGE            # assemblages par page du récapitulatif (le kit : deux lignes chacun)
TITRE_RECAP = "Récapitulatif des assemblages"


def papier():
    """Le papier de la garde, du sommaire et du récapitulatif : A3 paysage (le papier du gabarit des notes acier,
    ``acier/note_a3/document.PAPIER``)."""
    from acier.note_a3.document import PAPIER
    return PAPIER


def garde(S, d, doc_meta, lignes, avant):
    """La garde et le sommaire du document (le nombre de pages de garde) : celle du gabarit des notes acier
    (``acier/note_a3/document.garde`` : sans la légende des couleurs, le sommaire A3 n'a pas de pastille)."""
    from acier.note_a3.document import garde as garde_a3
    return garde_a3(S, d, doc_meta, lignes, avant=avant)


def mode_de(e):
    """Le MODE d'un assemblage qui en a deux, pour le sommaire d'un document en A3 : le pied de poteau, son calcul
    manuel ou sa vérification complète — deux lignes du sommaire portaient le même titre (relecture NA3 du
    13/12/2026) ; "" pour les autres."""
    if e.get("type") != "platine_beton":
        return ""
    from acier.assemblages.pied_poteau.platine_beton import entrees as EP
    return " · calcul manuel" if EP.est_manuel(e.get("values") or {}) else " · vérification complète"


def titre_de(type_id):
    t = registre.trouver(type_id)
    return t[1].titre if t else str(type_id)


def infos_note(infos, e):
    """Les informations du cartouche d'UNE note dans le rapport : celles du
    projet, la partie complétée du repère pour que chaque note se reconnaisse."""
    u = e.get("values") or {}
    infos = infos or {}
    rep = modele.repere(e)
    partie = " · ".join(x for x in (str(infos.get("partie") or ""), rep) if x)
    return {"nom_projet": str(infos.get("nom_projet") or u.get("id_projet") or ""),
            "partie": partie or str(u.get("id_rep") or ""),
            "date": str(infos.get("date") or u.get("id_date") or datetime.today().strftime("%d/%m/%Y")),
            "indice": str(infos.get("indice") or "0"),
            "visserie": str(e.get("visserie") or "")}


def etat_de(R):
    if R is None:
        return "err"
    if R.verified:
        if R.get("a_verifier"):
            return "av"
        return "att" if (R.reserve or R.alerts) else "ok"
    return "ko"


def lignes_sommaire(elems):
    """Les lignes du sommaire de la garde, une par note : le titre et la page seulement — la description, le taux et
    l'état de chaque assemblage sont au récapitulatif qui suit (une information à un seul endroit, décision du
    12/12/2026)."""
    return [dict(titre=f"{modele.repere(e) or '—'} — {titre_de(e['type'])}{mode_de(e)}", pages=n)
            for (e, _i, _p, n) in elems]


def ligne_recap_sommaire(n_recap):
    """La ligne « Récapitulatif des assemblages » du sommaire ; aucune quand le document n'a pas de récapitulatif (un
    seul assemblage : ``pages_recap``)."""
    return [dict(titre=TITRE_RECAP, pages=n_recap)] if n_recap else []


def pages_recap(n_elems):
    """Les pages du récapitulatif : la règle du kit (``recapitulatif.pages`` — aucune pour un seul assemblage, décision
    du propriétaire du 13/12/2026 : son bandeau suffit)."""
    return RC.pages(n_elems, CAP_RECAP)


# les colonnes du récapitulatif des assemblages (le kit : ``acier/note_a3/recapitulatif``, une source avec le choix de
# profilé, NA4 7/7) : le repère, le type ; le détail (les profilés, les efforts) et la dimensionnante dessous
COLONNES_RECAP = (RC.Colonne("REPÈRE", 24), RC.Colonne("ASSEMBLAGE", 70))


def _recap(S, d, doc, elems):
    """Le récapitulatif : CAP_RECAP assemblages par page, chacun sur DEUX lignes (consolidation du 02/11/2026) — le
    repère, le type, le taux et la pastille d'état ; puis, en retrait et plus discrètes, les profilés et les efforts, et
    la vérification dimensionnante (six colonnes de texte et une pastille ne tenaient pas sur une ligne : un récapitulatif
    qui perd l'effort repris ne récapitule plus rien). Le dessin est celui du kit (``recapitulatif.dessiner``, NA4 7/7 :
    les mots communs, « TAUX » et « dimensionnant : »). Retourne le nombre de pages dessinées."""
    sans = bool(doc.get("sans_taux"))           # la note SANS les taux (acier/assemblages/note_kit.py)
    elements = []
    for e, info, _pdf, _n in elems:
        # (un rapport en A3 : « taux » est écrit à une décimale, comme dans les notes — note_a3.ligne_recap)
        eta = (info["taux"] if info.get("taux") else "—" if info.get("eta") is None
               else "> 999 %" if info["eta"] > 9.99 else f"{info['eta'] * 100:.0f} %")
        elements.append(RC.Element([modele.repere(e) or "—", titre_de(e["type"])], eta, ETATS[info["etat"]], info["etat"],
                                   modele.description(e.get("values") or {}), info.get("gov") or ""))
    return RC.dessiner(S, d, doc, TITRE_RECAP, COLONNES_RECAP, elements, sans, legende=LEGENDE, par_page=CAP_RECAP)
