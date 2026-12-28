# -*- coding: utf-8 -*-
"""Le document d'un PROJET d'assemblages, ses PIÈCES COMMUNES : la garde et son sommaire (``garde``,
``lignes_sommaire``, ``ligne_recap_sommaire``), le RÉCAPITULATIF (``_recap`` : une ligne par assemblage — profilés,
efforts, taux maximal, vérification dimensionnante, état ; ``pages_recap``), le papier (``en_a3``, ``papier``) et ce que
chaque note reçoit (``infos_note``, ``etat_de``, ``titre_de``, ``mode_de``).

L'ASSEMBLEUR du document est la note du site, ``api_web/note_assemblages.document`` : il dessine la garde et le
récapitulatif avec ces pièces, y joint la note de chaque assemblage, pose un signet par partie. Jusqu'au 27/12/2026 ce
fichier portait aussi l'assembleur de l'écran Streamlit (``generer_rapport``, ``notes``) : il est parti avec les écrans.

La garde est celle des notes Poutre / Dalle (``ndc_pdf.styles.Style.garde_lignes``) : même bandeau, même cartouche,
même sommaire ; les numéros de page sont calculés sur les notes réellement produites (c'est le PDF qui fait foi), et le
sommaire continue sur une deuxième page de garde au-delà de onze lignes. En A3, sans la légende des couleurs : son
sommaire n'a pas de pastille (``garde`` : celle du gabarit des notes acier, ``acier/note_a3/document.garde``).

Le PAPIER (décision du propriétaire du 10/12/2026, ``acier/assemblages/note_a3.py``) : un document dont TOUS les
assemblages sont d'un type converti (``note_a3.en_a3``) est ENTIER en A3 paysage — garde, sommaire, récapitulatif
(``papier``), la note A3 de chaque assemblage. Depuis le lot NA3 (12/12/2026), les huit types sont convertis : tout
document est en A3. La branche de l'ancien format (garde et récapitulatif A4 portrait, notes A4 paysage) reste écrite —
un document ne mélange pas les formats — mais aucun type ne la prend plus.
"""
from datetime import datetime

from reportlab.lib.pagesizes import A4

from acier import registre
from acier import projet as modele
from acier.note_a3 import recapitulatif as RC

A4P = A4
TITRE = "Assemblages métalliques"
BUREAU = "Bureau d'Études Valens · Note de calcul"
LEGENDE = ("Vert : vérifié   ·   Ocre : vérifié sous réserve des alertes, ou à vérifier   ·   "
           "Rouge : non vérifié ou calcul impossible")
# « av » : à vérifier — un contrôle hors périmètre au-delà de 100 % (pied de poteau, brief v12 § 19.1 point 4)
ETATS = {"ok": "Vérifié", "att": "Sous réserve", "av": "À vérifier", "ko": "Non vérifié", "err": "Calcul impossible"}
CAP_RECAP = RC.PAR_PAGE            # assemblages par page du récapitulatif (le kit : deux lignes chacun)
TITRE_RECAP = "Récapitulatif des assemblages"


def en_a3(projet) -> bool:
    """Le rapport de ce projet est-il en A3 ? (tous ses assemblages d'un type converti : ``note_a3.en_a3``)"""
    from acier.assemblages.note_a3 import en_a3 as regle
    return regle(e.get("type") for e in modele.entrees(projet))


def papier(a3):
    """Le papier de la garde, du sommaire et du récapitulatif : A3 paysage dans un rapport en A3 (le papier du
    gabarit des notes acier, ``acier/note_a3/document.PAPIER``), A4 portrait sinon."""
    if a3:
        from acier.note_a3.document import PAPIER
        return PAPIER
    return A4P


def garde(S, d, doc_meta, lignes, avant, a3):
    """La garde et le sommaire du document (le nombre de pages de garde) : en A3, celle du gabarit des notes acier
    (``acier/note_a3/document.garde`` : sans la légende des couleurs, le sommaire A3 n'a pas de pastille) ; en A4,
    celle des notes Poutre / Dalle, avec sa légende (``LEGENDE``)."""
    if a3:
        from acier.note_a3.document import garde as garde_a3
        return garde_a3(S, d, doc_meta, lignes, avant=avant)
    return S.garde_lignes(d, doc_meta, lignes, legende=LEGENDE, avant=avant)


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


def _couleur(style, etat):
    return {"ok": style.ok, "att": style.att, "av": style.att, "ko": style.ko}.get(etat, style.mut)


def lignes_sommaire(elems, style, a3=False):
    """Les lignes du sommaire de la garde, une par note. Dans un document en A3 (``a3``), le titre et la page
    seulement : la description, le taux et l'état de chaque assemblage sont au récapitulatif qui suit (une information
    à un seul endroit, décision du 12/12/2026) ; l'A4 garde son sommaire, à l'octet."""
    if a3:
        return [dict(titre=f"{modele.repere(e) or '—'} — {titre_de(e['type'])}{mode_de(e)}", pages=n)
                for (e, _i, _p, n) in elems]
    return [dict(titre=f"{modele.repere(e) or '—'} — {titre_de(e['type'])}",
                 sous=modele.description(e.get("values")), etat=ETATS[info["etat"]],
                 couleur=_couleur(style, info["etat"]), pages=n)
            for (e, info, _pdf, n) in elems]


def ligne_recap_sommaire(n_recap, sous, a3=False):
    """La ligne « Récapitulatif des assemblages » du sommaire ; en A3, sans le sous-titre qui dit ce qu'il contient ;
    aucune quand le document n'a pas de récapitulatif (un seul assemblage : ``pages_recap``)."""
    if not n_recap:
        return []
    return [dict(titre=TITRE_RECAP, pages=n_recap)] if a3 else [dict(titre=TITRE_RECAP, sous=sous, pages=n_recap)]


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
