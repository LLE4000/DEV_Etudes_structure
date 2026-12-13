# -*- coding: utf-8 -*-
"""Rapport d'un PROJET d'assemblages : page(s) de garde — bandeau, cartouche,
sommaire avec pastille et numéro de page —, un RÉCAPITULATIF (une ligne par
assemblage : profilés, efforts, taux maximal, vérification dimensionnante,
état), puis la note de chaque assemblage telle que son module la produit, le
tout assemblé en un seul PDF avec un signet par partie. Sans Streamlit :
``generer_rapport(projet, infos)`` rend les octets.

La garde est celle des notes Poutre / Dalle (``ndc_pdf.styles.Style.garde_lignes``) :
même bandeau, même cartouche, même sommaire ; les numéros de page sont
calculés sur les notes réellement produites (c'est le PDF qui fait foi), et le sommaire continue sur une
deuxième page de garde au-delà de onze lignes. En A3, sans la légende des couleurs : son sommaire n'a pas de
pastille (``garde`` : celle du gabarit des notes acier, ``acier/note_a3/document.garde``).

Une entrée dont le calcul ou la note échoue ne fait pas échouer le rapport :
elle y figure par une page d'erreur et une pastille « calcul impossible ».

Le PAPIER (décision du propriétaire du 10/12/2026, ``acier/assemblages/note_a3.py``) : un rapport dont TOUS les
assemblages sont d'un type converti (``note_a3.en_a3``) est ENTIER en A3 paysage — garde, sommaire, récapitulatif
(``papier``), la note A3 de chaque assemblage (``_note_de`` : la règle ``note_a3.generateur``), une page d'erreur.
Depuis le lot NA3 (12/12/2026), les huit types sont convertis : tout rapport est en A3. La branche de l'ancien format
(garde et récapitulatif A4 portrait, notes A4 paysage) reste écrite — un document ne mélange pas les formats — mais
aucun type ne la prend plus.
"""
import importlib
import os
import tempfile
from datetime import datetime

from reportlab.lib.pagesizes import A4, landscape

from acier import registre
from acier import projet as modele
from ndc_pdf import data as ndc_data
from ndc_pdf.kit import Doc, chip, mix
from ndc_pdf.styles import Encre

A4P, A4L = A4, landscape(A4)
TITRE = "Assemblages métalliques"
BUREAU = "Bureau d'Études Valens · Note de calcul"
LEGENDE = ("Vert : vérifié   ·   Ocre : vérifié sous réserve des alertes, ou à vérifier   ·   "
           "Rouge : non vérifié ou calcul impossible")
# « av » : à vérifier — un contrôle hors périmètre au-delà de 100 % (pied de poteau, brief v12 § 19.1 point 4)
ETATS = {"ok": "Vérifié", "att": "Sous réserve", "av": "À vérifier", "ko": "Non vérifié", "err": "Calcul impossible"}
CAP_RECAP = 20                     # assemblages par page du récapitulatif (deux lignes
                                   # chacun, pas de 32 pt ; 654 pt utiles sous l'en-tête)
TITRE_RECAP = "Récapitulatif des assemblages"


def _module(type_id):
    t = registre.trouver(type_id)
    if not t or not t[1].disponible:
        raise ValueError(f"Type d'assemblage inconnu : {type_id}")
    return registre.charger(t[1])


def _note_de(m, cle=None, a3=False):
    """Le générateur de la note de l'assemblage dont ``m`` est l'écran (``cle`` : sa configuration) : son ``note.py``,
    ou son ``note_a3.py`` dans un rapport en A3 (``a3`` ; la règle : ``note_a3.generateur``)."""
    from acier.assemblages.note_a3 import generateur
    return importlib.import_module(generateur(m.__name__.rsplit(".", 1)[0], cle, a3))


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


def _page_erreur(e, message, page=A4L):
    """Une page qui dit pourquoi la note manque : A4 paysage, ou ``page`` (A3 paysage dans un rapport en A3)."""
    fd, chemin = tempfile.mkstemp(suffix=".pdf", prefix="erreur_assemblage_")
    os.close(fd)
    S = Encre()
    d = Doc(chemin, page, title="Note de calcul")
    d.new_page(page)
    d.t(S.margin, d.H - 48, f"{modele.repere(e) or '—'} — {titre_de(e['type'])}", S.f_h, 14, S.ink)
    d.t(S.margin, d.H - 72, "CALCUL IMPOSSIBLE", S.f_v, 8, S.ko, track=1.6)
    d.t(S.margin, d.H - 92, d.fit(message, S.f_b, 9, d.W - 2 * S.margin), S.f_b, 9, S.mut)
    d.t(S.margin, d.H - 110, "Ouvrir l'assemblage dans l'application pour corriger ses données.", S.f_b, 9, S.mut)
    d.save()
    with open(chemin, "rb") as fh:
        data = fh.read()
    os.remove(chemin)
    return data


def notes(projet, infos):
    """``[(entrée, info, octets, nb_pages), …]`` dans l'ordre du projet ;
    ``info`` = ``{"etat", "eta", "gov"}`` (taux maximal et vérification
    dimensionnante, None / message en cas d'échec)."""
    # pymupdf est chargé ICI, pas en tête du module : la garde et le récapitulatif
    # (lignes_sommaire, _recap…) servent aussi la note du site, dans un navigateur
    # qui n'a pas pymupdf (api_web/note_assemblages.py) — sans effet sur le rapport
    import pymupdf
    a3 = en_a3(projet)
    out = []
    for e in modele.entrees(projet):
        try:
            m = _module(e["type"])
            u = {k: m.ecran_saisie.valeur_widget(k, (e.get("values") or {}).get(k)) for k in m.CLES}
            R = m.compute(u)
            mod = _note_de(m, e["type"], a3)
            pdf = mod.generer_note(R, infos_note(infos, e))
            info = {"etat": etat_de(R), "eta": float(R.eta_max or 0.0), "gov": R.gov.label if R.gov else ""}
            if a3 and hasattr(mod, "TYPE"):         # un rapport en A3 : taux et dimensionnante comme dans la note
                from acier.assemblages.note_a3 import ligne_recap
                info.update(ligne_recap(mod.TYPE, R))
        except Exception as exc:  # noqa: BLE001 — le rapport doit sortir, l'erreur s'y lit
            message = f"{type(exc).__name__}: {exc}"
            # (la page d'erreur prend le papier des notes : A3 paysage dans un rapport en A3, A4 paysage sinon)
            pdf = _page_erreur(e, message, papier(True)) if a3 else _page_erreur(e, message)
            info = {"etat": "err", "eta": None, "gov": message}
        n = pymupdf.open(stream=pdf, filetype="pdf").page_count
        out.append((e, info, pdf, n))
    return out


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
    """La ligne « Récapitulatif des assemblages » du sommaire ; en A3, sans le sous-titre qui dit ce qu'il contient."""
    return [dict(titre=TITRE_RECAP, pages=n_recap)] if a3 else [dict(titre=TITRE_RECAP, sous=sous, pages=n_recap)]


def pages_recap(n_elems):
    return max(1, -(-n_elems // CAP_RECAP))


def _recap(S, d, doc, elems):
    """Le récapitulatif : un tableau, CAP_RECAP lignes par page (portrait,
    même bandeau que la garde). Retourne le nombre de pages dessinées.

    Chaque assemblage tient sur DEUX lignes (consolidation du 02/11/2026) :
    la première porte le repère, le type, le taux et la pastille d'état ; la
    seconde, en retrait et plus discrète, les profilés et les efforts puis la
    vérification dimensionnante. Six colonnes de texte et une pastille ne
    tiennent pas sur la largeur d'une A4 portrait : le type, les profilés et
    la dimensionnante sortaient tous les trois coupés d'un « … », et un
    récapitulatif qui perd l'effort repris ne récapitule plus rien. Les deux
    lignes rendent au texte long la LARGEUR de la page."""
    W, H = d.W, d.H
    m = 52
    x_rep = m + 24                              # repère
    x_tit = x_rep + 46                          # type (et, en dessous, le détail)
    l_eta = 46                                  # largeur de la colonne du taux
    l_etat = 68                                 # réserve de la pastille d'état
    x_eta = W - m - l_etat - l_eta
    sans = bool(doc.get("sans_taux"))           # la note SANS les taux (acier/assemblages/note_kit.py)
    n_pages = 0
    for debut in range(0, max(1, len(elems)), CAP_RECAP):
        d.new_page((W, H))
        n_pages += 1
        d.box(0, H - 96, W, 96, fill=S.panel)
        d.t(m, H - 44, doc.get("bureau", ""), S.f_v, 8.6, S.acc, track=1.6)
        d.t(m, H - 72, TITRE_RECAP + (" (suite)" if debut else ""), S.f_h, 18, S.ink)
        d.line(m, H - 96, W - m, H - 96, S.acc, 1.2)
        y = H - 122
        # en-têtes déjà en capitales : « η » passé en majuscule deviendrait « Η »
        for lab, x in (("N°", m), ("REPÈRE", x_rep), ("ASSEMBLAGE", x_tit),
                       ("η MAX", x_eta), ("ÉTAT", W - m - l_etat)):
            if sans and lab == "η MAX":             # (la note SANS les taux : l'état suffit — note_kit.sans_taux)
                continue
            d.t(x, y, lab, S.f_v, 6.6, S.mut, track=1.1)
        y -= 6
        d.line(m, y, W - m, y, S.acc, 0.8)
        for i, (e, info, _pdf, _n) in enumerate(elems[debut:debut + CAP_RECAP], start=debut):
            y -= 21
            etat = info["etat"]
            u = e.get("values") or {}
            # (un rapport en A3 : « taux » est écrit à une décimale, comme dans les notes — note_a3.ligne_recap)
            eta = (info["taux"] if info.get("taux") else "—" if info.get("eta") is None
                   else "> 999 %" if info["eta"] > 9.99 else f"{info['eta'] * 100:.0f} %")
            d.t(m, y, f"{i + 1:02d}", S.f_h, 8.0, mix(S.acc, "#FFFFFF", 0.55))
            d.t(x_rep, y, modele.repere(e) or "—", S.f_h, 8.4, S.ink)
            d.t(x_tit, y, d.fit(titre_de(e["type"]), S.f_h, 8.4, x_eta - x_tit - 8), S.f_h, 8.4, S.ink)
            if not sans:
                d.t(x_eta, y, eta, S.f_v, 8.0, _couleur(S, etat))
            chip(d, W - m, y - 2, ETATS[etat].upper(), S.f_v, 6.4, "#FFFFFF",
                 _couleur(S, etat), align="right")
            gov = info.get("gov") or ""
            detail = modele.description(u) + (" · dimensionnante : " + gov if gov else "")
            d.t(x_tit, y - 11, d.fit(detail, S.f_b, 7.4, W - m - x_tit), S.f_b, 7.4, S.mut)
            d.line(m, y - 17, W - m, y - 17, mix(S.rule, S.ink, 0.06), 0.5)
            y -= 11
        d.t(m, 46, LEGENDE, S.f_b, 7.4, S.mut)
    return n_pages


def generer_rapport(projet, infos):
    """Le rapport (bytes) : garde(s), récapitulatif, notes ; signets."""
    import pymupdf                    # chargé ici : voir notes()
    infos = infos or {}
    elems = notes(projet, infos)
    S = Encre()
    a3 = en_a3(projet)
    lignes = lignes_sommaire(elems, S, a3)
    n_recap = pages_recap(len(elems))
    avant = ligne_recap_sommaire(n_recap, "Taux de travail et vérification dimensionnante de chaque assemblage", a3)
    doc_meta = ndc_data.construire_doc(infos, date_defaut=datetime.today().strftime("%d/%m/%Y"))
    doc_meta["bureau"], doc_meta["titre"] = BUREAU, TITRE

    fd, chemin = tempfile.mkstemp(suffix=".pdf", prefix="garde_assemblages_")
    os.close(fd)
    page = papier(a3)
    d = Doc(chemin, page, title=f"Note de calcul — {TITRE}")
    d.new_page(page)
    n_garde = garde(S, d, doc_meta, lignes, avant, a3)
    n_recap_dessine = _recap(S, d, doc_meta, elems)
    d.save()
    with open(chemin, "rb") as fh:
        tete = fh.read()
    os.remove(chemin)
    assert n_recap_dessine == n_recap, "le sommaire et le récapitulatif ne comptent pas les mêmes pages"

    out = pymupdf.open()
    out.insert_pdf(pymupdf.open(stream=tete, filetype="pdf"))
    toc = [[1, "Récapitulatif", n_garde + 1]]
    page = n_garde + n_recap + 1
    for (e, info, pdf, n), lg in zip(elems, lignes):
        out.insert_pdf(pymupdf.open(stream=pdf, filetype="pdf"))
        toc.append([1, lg["titre"], page])
        page += n
    out.set_toc(toc)
    out.set_metadata({"title": f"Note de calcul — {TITRE}", "author": "Bureau d'Études Valens"})
    data = out.tobytes(garbage=3, deflate=True)
    out.close()
    return data
