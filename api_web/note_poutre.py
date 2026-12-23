# -*- coding: utf-8 -*-
"""La NOTE DE CALCUL PDF du module « Poutres béton armé » sur le site.

Elle n'est pas réécrite : c'est le générateur VALIDÉ de l'écran Streamlit (``modules/export_pdf.py`` v3.0, mise en page
``ndc_pdf``) qui la produit, dans le navigateur (Pyodide), à partir des valeurs que l'écran Streamlit aurait en mémoire
pour la même poutre. Ce fichier TRADUIT l'état du site (``beton/poutre``, normalisé) en ces valeurs (clés ``b<i>_…``,
``b<i>_sec<j>_…`` de ``st.session_state``), appelle ``export_pdf._collecter_resultats`` — qui refait le calcul avec
``_compute_section``, le calcul du PDF Streamlit — puis complète chaque planche de ce que le site sait en plus :

- la RÉPARTITION des barres de chaque lit (abscisses « x » du moteur) et l'étiquette « L1 : 2Ø16 » ;
- les armatures LATÉRALES du site (imposées ou automatiques : la même règle que le PDF) ;
- les DISPOSITIONS CONSTRUCTIVES (espacements EC2 8.2(2), enrobage, barres dans l'étrier, angles des cadres) ;
- l'ÉTAT de la planche : jamais « Vérifié » sans effort (« Données incomplètes »), « À surveiller » quand une
  disposition l'est ;
- (audit du 28/11/2026) ce que l'ÉCRAN dit en plus : la bande de τ et ce qu'elle demande (F2, PF-09), le verdict d'une
  face non conforme pour acier excessif ou d ≤ 0 (F1, comme la dalle), et des « Observations » sous les données du
  panneau de gauche (en fin de planche quand la place y manque) — les avertissements de la poutre, ce qui n'est PAS
  vérifié (la phrase de l'écran ; sans effort tranchant, τ et les étriers), le rappel du jeu de pose et de l'arrondi
  (F4, PF-11, F16) ; les sollicitations dites de service (F6) ; un nom trop long coupé dans le titre (F18).

Le calcul de la planche est donc celui de Streamlit ; ``tests/test_note_poutre.py`` prouve, cas par cas, qu'il rend
les mêmes grandeurs que le moteur du site (h_min, A_s,req, A_s,min, τ, s_lim…) : la note dit ce que l'écran affiche.

Plusieurs poutres : une note, une planche par section, dans l'ordre des poutres. Chaque poutre est traduite à part (les
réglages « globaux » de Streamlit — γ_s, jeux, armatures de peau — sont propres à chaque poutre du site), puis les
planches sont réunies dans un seul document.
"""
import base64
import copy
import json
import os
from datetime import datetime
from typing import Dict, List, Optional

from beton.poutre import entree as EN
from beton.poutre import moteur as MO

from .poutre_streamlit import valeurs  # noqa: F401 — la traduction vers l'écran Streamlit (un seul endroit)

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ETAT_INCOMPLET = "Données incomplètes"
TITRE_OBSERVATIONS = "Observations"         # (le mot de la note des dalles, api_web/note_dalle.py)
TITRE_SOLLICITATIONS = "SOLLICITATIONS (ELS)"


TAILLE_TITRE_PLANCHE = 14            # (le titre d'une planche du kit : ``ndc_pdf.styles.Style._page_planche``)


def _coupe_nom(nom: str) -> str:
    """Un nom de poutre ou de section au plus de P.NOM_MAX caractères dans le titre de la planche (« … » s'il est
    coupé) : une note relue d'avant la borne de la saisie ne déborde pas sur la date et l'état (audit du 28/11/2026,
    F18). La coupe passe par la troncature du kit (``ndc_pdf.kit.fit``, dans la police et la taille du titre de la
    planche, à la largeur de ses NOM_MAX − 1 premiers caractères et de « … ») : le relevé des gardes des notes la voit
    (lot DH, étape 3 ; aucune note du corpus ne la fait)."""
    from . import poutre as P
    nom = str(nom or "")
    if len(nom) <= P.NOM_MAX:
        return nom
    from ndc_pdf import kit as K
    from ndc_pdf.fonts import register_all, string_width
    from ndc_pdf.styles import Encre
    register_all()
    police, taille = Encre.f_h, TAILLE_TITRE_PLANCHE
    return K.fit(nom, police, taille, string_width(nom[:P.NOM_MAX - 1].rstrip() + "…", police, taille))


def observations(p: Dict, calc: Dict, rs: Dict, premiere: bool) -> List[str]:
    """Ce que l'écran dit d'une section en plus de ses vérifications, en texte (la rubrique « Observations » de sa
    planche) : sur la première planche de la poutre, ses avertissements (enrobage nul…) ; puis, sur chaque planche, ce
    qui n'est pas vérifié — la phrase de l'écran (P.NON_VERIFIEES_POUTRE) et, sans effort tranchant, τ et les étriers
    (« non effectuée » à l'écran) — et le rappel du jeu de pose et de l'arrondi sous le dessin (C.rappel_jeu). Les
    textes de l'écran, une source (audit du 28/11/2026, F4, PF-11, F16)."""
    from . import commun as C
    from . import poutre as P
    out = [a["message"] for a in calc.get("avertissements", [])] if premiere else []
    out.append(P.NON_VERIFIEES_POUTRE)
    nv = rs.get("non_verifiees") or []
    if nv:
        noms = [P.COURTS.get(x["cle"], x["nom"]) for x in nv]
        noms = [noms[0]] + [n[0].lower() + n[1:] for n in noms[1:]]
        out.append(f"{' et '.join(noms)} : non effectués, {nv[0]['raison']}.")
    rappel = C.rappel_jeu(p["jeu_premier_lit"], p.get("arrondi", 0.0), "Lits dessinés")
    if rappel:
        out.append(rappel + ".")
    return out


def _verdict_site(v_pdf: Dict, v: Dict, rs: Dict) -> None:
    """Le verdict d'une face que le moteur déclare non conforme pour une raison que « A_s ≥ A_s,néc » ne dit pas : acier
    excessif (A_s couvre A_s,néc), ou d ≤ 0 quel que soit le taux — la comparaison qui la rend non conforme, comme l'écran
    (api_web/poutre._comparaison) et la note des dalles (api_web/note_dalle._verdict_site). Audit du 28/11/2026, F1 : la
    note écrivait « 3217 mm² < section d'armature requise : 145 mm² », une inégalité fausse."""
    from ndc_pdf import data as ND
    if v["etat"] != MO.NOK or (v["taux"] > 1 and "d_utile_negatif" not in v["motifs"]):
        return
    face = "inférieure" if v["cle"] == "inf" else "supérieure"
    if "d_utile_negatif" in v["motifs"]:
        txt = (f"Hauteur utile {face} : d = {ND.fn(rs['grandeurs']['d_' + v['cle']], 1)} cm ≤ 0 — lits incompatibles avec "
               "la hauteur de la poutre")
    elif "acier_excessif" in v["motifs"]:
        txt = (f"Section d'armature {face} : {ND.fn(v['limite'], 0)} mm² > section d'armature maximale : "
               f"{ND.fn(v['As_max'], 0)} mm² (acier excessif)")
    else:
        return
    v_pdf["verdicts"] = [dict(etat="ko", texte=ND._unites_insecables(txt))]


def _beton() -> Dict:
    with open(os.path.join(RACINE, "beton_classes.json"), encoding="utf-8") as f:
        return json.load(f)


def resultats(etat: Dict) -> List[Dict]:
    """Les planches de la note (les payloads de ``ndc_pdf.data.construire_sections``) : celles du PDF Streamlit, une
    par section de chaque poutre, complétées des clés du site (abscisses et étiquettes des lits, latérales,
    dispositions, état)."""
    from modules import export_pdf as EP
    beton = _beton()
    out = []
    for bi, p in enumerate(etat["poutres"]):
        p = EN.normaliser(p)
        calc = MO.verifier(p)
        beams, vals = valeurs(p, bi + 1)
        planches = EP._collecter_resultats(beams, vals, beton)
        # le taux d'armature de la POUTRE ne va dans la note (le bloc « TAUX D'ARMATURE » du générateur) que si on le
        # DEMANDE : l'option allumée, des longueurs données, ET la case « dans la note de calcul » cochée (p["taux"]
        # ["note"]) — on ne donne pas toujours le taux à qui reçoit la note (demande de l'ingénieur, 10/11/2026).
        # C'est le nombre de l'écran, calculé par le moteur du site.
        ta = (calc.get("taux_armature") or {}).get("poutre") if (p.get("taux") or {}).get("note") else None
        from . import poutre as P
        for k, (pl, rs) in enumerate(zip(planches, calc["sections"])):
            R = pl["R"]
            pl["site"] = rs
            pl["observations"] = observations(p, calc, rs, k == 0)
            for cle in ("poutre", "section"):
                if isinstance(pl.get(cle), str):
                    pl[cle] = _coupe_nom(pl[cle])
            v_tau = next((v for v in rs["verifications"] if v["cle"] == "tau"), None)
            if R.get("shear") and v_tau is not None and v_tau.get("besoin") in ("barres_inclinees_et_etriers", "inacceptable"):
                # ce que la bande demande, les mots de l'écran (une source : P.BESOINS) — audit du 28/11/2026, F2, PF-09
                R["shear"]["besoin_site"] = (f"bande {v_tau['bande']} : " if v_tau["bande"] != "hors" else "") + P.BESOINS[v_tau["besoin"]]
            if ta:
                pl["ta_global"] = ta["taux"]
            for face in ("inf", "sup"):
                for j, (lit, geo) in enumerate(zip(R[f"geo_{face}"]["lits"], rs["geometrie"][face]["lits"])):
                    lit["x"] = list(geo["x"])
                    lit["e_reel"] = geo["reel"]          # le dessin pose le lit à sa position réelle (beton/position.py)
                    lit["label"] = f"L{j + 1} : {geo['n']}Ø{geo['d']}"
            lat = rs["geometrie"]["laterales"]
            # les axes des latérales : au contact du nu intérieur de l'étrier (le dessin du site, dispositions.py)
            xg = rs["grandeurs"]["enrobage_calcul"] + rs["grandeurs"]["d_etrier"] / 10.0 + float(lat["d"]) / 20.0
            pl["peau"] = ({"d": lat["d"], "n": lat["n"], "ys": list(lat["ys"]), "xs": [xg, p["b"] - xg]}
                          if lat["n"] else None)
            # l'emprise exacte de chaque ligne d'effort tranchant (mm depuis la face gauche) : le dessin la pose telle quelle
            cads = rs["geometrie"]["etriers"]["cadres"]
            pl["cadres_geo"] = [{"x0": cd["x0"] * 10.0, "x1": cd["x1"] * 10.0} for cd in cads]
            if len(pl.get("stirrups") or []) != len(cads):
                # sans effort tranchant, la planche Streamlit ne garde que la première ligne : le dessin les veut toutes
                pl["stirrups"] = [{"type": cd["type"], "d": cd["d"], "brins": cd["brins"],
                                   "from": None if cd["complet"] else cd["de"], "to": None if cd["complet"] else cd["a"]}
                                  for cd in cads]
            pl["dispositions"] = rs["dispositions"]
            if not rs["sollicitee"]:
                pl["etat_label"] = ETAT_INCOMPLET
            else:
                pl["etat_label"] = {MO.NOK: "Non vérifié", MO.WARN: "À surveiller"}.get(rs["statut_complet"], "Vérifié")
            out.append(pl)
    return out


def completer(sec: Dict, pl: Dict) -> None:
    """Une planche mise en forme (``construire_sections``) complétée de ce que l'écran dit : le verdict d'une face non
    conforme pour acier excessif ou d ≤ 0 (les vérifications 2 et 3), les sollicitations dites de service (le titre du
    bloc : les efforts saisis sont des valeurs ELS — audit du 28/11/2026, F6), et les « Observations » à écrire sous les
    données du panneau de gauche (``_style``), ou en fin de planche quand la place y manque (``document``)."""
    rs = pl.get("site")
    if rs is None:
        return
    par_cle = {v["cle"]: v for v in rs["verifications"]}
    for v_pdf, f in zip(sec["verifs"][1:3], ("inf", "sup")):
        _verdict_site(v_pdf, par_cle[f], rs)
    # les OBSERVATIONS sous les données du panneau de gauche, quand la place y est (la mécanique de la note des dalles :
    # api_web/note_dalle._Blocs, _style) ; sinon, en fin de planche (``document``, ``_observations_en_fin``)
    from . import note_dalle as NDL
    sec["blocs"] = NDL._Blocs([(TITRE_SOLLICITATIONS if t == "SOLLICITATIONS" else t, lignes) for t, lignes in sec["blocs"]],
                              pl.get("observations") or [])


def _observations_en_fin(sec: Dict) -> None:
    """Le repli : les observations en fin de planche, une vérification de plus (du texte, sans verdict)."""
    from . import note_dalle as NDL
    textes = list(sec["blocs"].observations)
    sec["blocs"].observations = []
    sec["verifs"].append(dict(num=len(sec["verifs"]) + 1, titre=TITRE_OBSERVATIONS,
                              items=[NDL.item_observation(" ".join(textes))], verdicts=[]))


def observations_de(sec: Dict) -> List[str]:
    """Les textes des observations d'une planche, où qu'elles soient écrites (sous les données, ou en fin de planche)."""
    textes = list(getattr(sec.get("blocs"), "observations", []) or [])
    for v in sec.get("verifs", []):
        if v.get("titre") == TITRE_OBSERVATIONS:
            textes += [it[-1] for it in v["items"] if it[0] in ("p", "pr")]
    return textes


def _style():
    """Le style du générateur (``export_pdf._style_ndc`` : la palette, deux colonnes de calcul), dont une planche qui
    déborde se POURSUIT sur une page suivante (``planche_suite``), et dont les données du panneau de gauche sont suivies
    des observations quand la place, sous elles, les contient (``note_dalle._hauteur_observations``, ``_ecrire_…``) ;
    sinon la place qui manque est notée (``_Blocs.manque``) et rien n'est écrit — ``document`` les reporte en fin de
    planche. Hériter du style est l'extension du kit : ni le kit ni le générateur ne changent."""
    from modules import export_pdf as EP
    from . import note_dalle as NDL
    base = EP._style_ndc(2)

    class StyleNote(type(base)):
        def _data(self, d, ms, x, y, w, blocs, *a, **k):
            bas = super()._data(d, ms, x, y, w, blocs, *a, **k)
            textes = getattr(blocs, "observations", None)
            if textes:
                besoin = NDL._hauteur_observations(d, self, textes, w)
                blocs.manque = max(0.0, besoin - (bas - (self.margin + NDL.MARGE_PANNEAU)))
                if not blocs.manque:
                    NDL._ecrire_observations(d, self, x, bas, w, textes)
            return bas
    s = StyleNote()
    s.n_cols = base.n_cols
    s.planche_suite = True             # (sur l'instance, comme avant : le kit peut la refuser — tests/test_note_poutre.py)
    return s


def document(etat: Dict, infos: Optional[Dict], chemin: str):
    """Le document construit (pas encore écrit) : la garde et les planches, comme ``generer_rapport_pdf`` — chaque
    planche en DEUX colonnes de calcul ; celle qui déborde se poursuit sur une page suivante, à la même mise en page,
    jamais une troisième colonne (le propriétaire, 14/11/2026 : la poutre, la dalle et la prédalle ont la même planche ;
    ``planche_suite`` du kit, la garde compte ses pages). Les observations d'une planche s'écrivent sous ses données ;
    quand la place y manque, elles passent en fin de planche (``d.replis`` : combien). ``d.warnings`` : ce qui déborde
    encore."""
    from ndc_pdf import data as ndc_data
    infos = infos or {}
    planches = resultats(etat)
    doc_meta = ndc_data.construire_doc(infos, date_defaut=datetime.today().strftime("%d/%m/%Y"))
    sections = ndc_data.construire_sections(planches)
    for sec, pl in zip(sections, planches):
        completer(sec, pl)
    # les fiches de la bibliothèque incluses dans la note (api_web/fiches.py) : après les planches, les pages
    # « Justifications de la bibliothèque » — rien quand la note n'en a aucune
    fiches = etat.get("fiches") or None
    d = _style().build(chemin, sections=sections, doc=doc_meta, fiches=fiches)
    replis = [sec for sec in sections if getattr(sec["blocs"], "manque", 0.0) and sec["blocs"].observations]
    if replis:
        for sec in replis:
            _observations_en_fin(sec)
        d = _style().build(chemin, sections=sections, doc=doc_meta, fiches=fiches)
    d.replis = len(replis)
    return d


def pdf(etat: Dict, infos: Optional[Dict] = None) -> bytes:
    """La note PDF (octets) : garde A4 portrait + une planche A4 paysage par section (une page, ou plusieurs quand elle
    se poursuit). Ce qui déborderait encore (le panneau de gauche, un texte plus haut qu'une colonne entière) est REFUSÉ
    avec un message : ce qui sort de la page serait perdu sans un mot — jamais une note tronquée."""
    import tempfile
    fd, chemin = tempfile.mkstemp(suffix=".pdf", prefix="note_poutre_")
    os.close(fd)
    try:
        d = document(etat, infos, chemin)
        if d.warnings:
            raise ValueError("La note ne tient pas sur sa planche (" + " ; ".join(d.warnings) + ") : elle ne sort pas "
                             "tronquée. Réduire le nombre d'observations de la section (dispositions constructives).")
        d.save()
        with open(chemin, "rb") as f:
            return f.read()
    finally:
        try:
            os.remove(chemin)
        except OSError:
            pass


def fichier(etat: Dict, infos: Optional[Dict] = None) -> Dict:
    """Le fichier à télécharger : {"nom", "type": "application/pdf", "base64"} (le routeur le contrôle)."""
    infos = dict(infos or {})
    nom = str(infos.get("nom") or "").strip() or (etat["poutres"][0].get("nom") or "Poutres")
    doc = {"nom_projet": str(infos.get("chantier") or "").strip() or nom,
           "partie": nom if str(infos.get("chantier") or "").strip() else "Poutres en béton armé",
           "indice": str(infos.get("indice") or "A"), "date": str(infos.get("date") or "")}
    octets = pdf(copy.deepcopy(etat), doc)
    from . import commun as C
    return {"nom": C.nom_fichier(f"Note de calcul - {nom}", "pdf"), "type": "application/pdf",
            "base64": base64.b64encode(octets).decode("ascii")}
