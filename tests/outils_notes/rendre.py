# -*- coding: utf-8 -*-
"""Le RENDU du corpus des notes (lot DH, G1) : chaque entrée relevée par la sonde, rendue dans un processus neuf,
RELEVÉ DES TEXTES ALLUMÉ (``ndc_pdf.releve_textes``) — une note A3 avec ET sans les taux.

    python3.12 tests/outils_notes/rendre.py <entrees.pkl> <part> <nparts> <dossier>

Pour chaque document : ``<nom>.pdf`` (la note) et ``<nom>.rel`` (pickle zlib : le relevé de la toile enregistrée —
zones, textes posés, lignes posées, replis, textes tronqués — ramené aux pages du PDF, et les COUPURES VUES : deux
lignes d'un même repli posées l'une sous l'autre) ; ``index_<part>.json`` : l'identité de chaque document.

La note ne dépend pas du jour : la date des générateurs est figée (``date_figee``, ``sources.DATE_FIXE``), reportlab
écrit en mode invariant (ni date de création, ni identifiant tiré au hasard).

Un DOCUMENT (``sources.DOCUMENT`` : le document des assemblages, le rapport de projet) est rendu en entier, puis ramené
à SES pages : la toile qu'il peint lui-même (garde, sommaire, récapitulatif) — ses notes A3 sont des documents à part.

``rendre(e, sans, releve=False)`` rend sans allumer le relevé (la preuve d'inertie, ``inerte.py``) : les toiles
enregistrées sont captées de la même façon.

Le relevé couvre aussi ce que les générateurs de ``modules/export_pdf*.py`` (reportlab platypus, intouchables ici)
posent : le crochet est posé DE CE CÔTÉ, sur reportlab — les lignes d'un ``Paragraph`` sont ses replis, la coupe
``SectionDrawing`` une zone « dessin »."""
import os
import sys

ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.dirname(os.path.dirname(ICI))
sys.path.insert(0, RACINE)
sys.path.insert(0, os.path.join(RACINE, "tests"))
os.chdir(RACINE)

from outils_notes import sources as CO  # noqa: E402
from outils_notes import date_figee as DF  # noqa: E402

DF.poser()                                        # AVANT tout module du dépôt : ils lisent la date figée

import hashlib  # noqa: E402
import importlib  # noqa: E402
import inspect  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import pickle  # noqa: E402
import time  # noqa: E402
import zlib  # noqa: E402

import pymupdf  # noqa: E402
from reportlab import rl_config  # noqa: E402

rl_config.invariant = 1
from reportlab.pdfgen import canvas as _cv  # noqa: E402
from reportlab.platypus import paragraph as _para  # noqa: E402

from ndc_pdf import releve_textes as RT  # noqa: E402

OCTETS = {}                     # rang de toile → octets enregistrés (relevé allumé)
SAUVEES = []                    # [(toile, octets)] dans l'ordre, relevé allumé ou non (le rendu éteint d'inerte.py)
_save, _data = _cv.Canvas.save, _cv.Canvas.getpdfdata


def _octets_toile(c):
    f = getattr(c, "_filename", None)
    try:
        if hasattr(f, "getvalue"):
            return f.getvalue()
        if isinstance(f, str) and os.path.isfile(f):
            with open(f, "rb") as fh:
                return fh.read()
    except Exception:  # noqa: BLE001
        return None
    return None


def save(self, *a, **k):
    r = _save(self, *a, **k)
    o = _octets_toile(self)
    if o:
        SAUVEES.append((self, o))
    if RT.ACTIF is not None:
        RT.ACTIF.sauvee(self)
        if o:
            OCTETS[RT.ACTIF.toile(self)] = o
    return r


def getpdfdata(self, *a, **k):
    r = _data(self, *a, **k)
    SAUVEES.append((self, r))
    if RT.ACTIF is not None:
        RT.ACTIF.sauvee(self)
        OCTETS[RT.ACTIF.toile(self)] = r
    return r


_cv.Canvas.save, _cv.Canvas.getpdfdata = save, getpdfdata


# ------------------------------------------------------------------ platypus (modules/export_pdf*.py)
def _texte_ligne(bl, ligne):
    if getattr(bl, "kind", 0) == 0:
        return " ".join(ligne[1]) if isinstance(ligne, tuple) else ""
    return "".join(getattr(w, "text", "") for w in getattr(ligne, "words", []))


_pwrap, _pdraw = _para.Paragraph.wrap, _para.Paragraph.drawOn


def pwrap(self, aw, ah):
    r = _pwrap(self, aw, ah)
    if RT.ACTIF is not None:
        bl = getattr(self, "blPara", None)
        if bl is not None and len(getattr(bl, "lines", [])) > 1:
            st = self.style
            self._dh_repli = RT.ACTIF.repli("paragraphe", [_texte_ligne(bl, x) for x in bl.lines], st.fontName,
                                            st.fontSize, aw)
    return r


def pdraw(self, canvas, x, y, _sW=0):
    if RT.ACTIF is not None and getattr(self, "_dh_repli", None) is not None:
        RT.ACTIF.toile(canvas)
        RT.ACTIF.lignes.append(dict(sorte="paragraphe-pose", repli=self._dh_repli, rang=None, toile=RT.ACTIF.toile(canvas),
                                    page=canvas.getPageNumber(), x=0, y=0, texte="", taille=0, police=None, zone=-1))
    return _pdraw(self, canvas, x, y, _sW)


_para.Paragraph.wrap, _para.Paragraph.drawOn = pwrap, pdraw


def _zone_flowable(module, classe):
    try:
        m = importlib.import_module(module)
        k = getattr(m, classe)
    except Exception:  # noqa: BLE001
        return
    vraie = k.draw

    def draw(self):
        with RT.zone("dessin", self.canv, 0, 0, getattr(self, "width", 0), getattr(self, "height", 0)):
            return vraie(self)
    k.draw = draw


_zone_flowable("modules.export_pdf", "SectionDrawing")


# ------------------------------------------------------------------ le rendu d'une entrée
_PARAMS_CHEMIN = CO.PARAMS_CHEMIN                 # (une liste, une source : l'empreinte d'un document ne les lit pas)


_fige = DF.fige


def _cible(e):
    if e["genre"] == "assemblages" and e["a3"] is True:            # (le générateur A3 du module qui l'a appelé)
        return getattr(importlib.import_module(e["module_appelant"]), "generer_note")
    module, attr = e["cible"].split(":")
    obj = importlib.import_module(module)
    for p in attr.split("."):
        obj = getattr(obj, p)
    return obj


def _pdf_de(res):
    if isinstance(res, (bytes, bytearray)) and bytes(res[:5]) == b"%PDF-":
        return bytes(res)
    if isinstance(res, (tuple, list)):
        for x in res:
            p = _pdf_de(x)
            if p:
                return p
    if isinstance(res, dict):
        import base64
        for v in res.values():
            if isinstance(v, (bytes, bytearray)) and bytes(v[:5]) == b"%PDF-":
                return bytes(v)
            if isinstance(v, str) and v.startswith("JVBERi"):
                return base64.b64decode(v)
            if isinstance(v, dict):
                p = _pdf_de(v)
                if p:
                    return p
    return None


def rendre(e, sans, releve=True):
    """(octets du PDF, relevé) d'une entrée ; ``sans`` : None (pas d'option), False / True (les taux) ; ``releve`` faux :
    rendu relevé ÉTEINT (le relevé rendu est None)."""
    fn = _cible(e)
    args, kwargs = pickle.loads(e["args"])
    args = tuple(CO.objet(x) for x in args)              # (un générateur donné par son nom)
    try:
        ba = inspect.signature(fn).bind(*args, **kwargs)
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        ba, params = None, {}
    sortie = None
    if ba is not None:
        for p in _PARAMS_CHEMIN:
            if p in ba.arguments:
                ba.arguments[p] = None
        if e["cible"].endswith("Style.build"):
            sortie = io.BytesIO()
            ba.arguments["path"] = sortie
        for k_, v in list(ba.arguments.items()):
            ba.arguments[k_] = _fige(v)
        option = CO.OPTION_TAUX_DOCUMENT.get(e["cible"])
        if sans is not None and option and isinstance(ba.arguments.get("etat"), dict):
            ba.arguments["etat"] = dict(ba.arguments["etat"], **{option: not sans})
        elif sans is not None and "infos" in params:
            ba.arguments["infos"] = dict(ba.arguments.get("infos") or {}, sans_taux=sans)
        args, kwargs = ba.args, ba.kwargs
    OCTETS.clear()
    del SAUVEES[:]

    def appel():
        res = fn(*args, **kwargs)
        if res is not None and hasattr(res, "save") and hasattr(res, "c"):          # un Doc du kit (Style.build)
            res.save()
            res = sortie.getvalue() if sortie is not None else None
        return res

    if releve:
        with RT.allume() as r:
            res = appel()
    else:
        r, res = None, appel()
    pdf = _pdf_de(res)
    if pdf is None and SAUVEES:
        pdf = SAUVEES[-1][1]
    if e["a3"] == CO.DOCUMENT and pdf is not None:
        pdf = tete_du_document(pdf, r)
    return pdf, r


def tete_du_document(pdf, r):
    """Les pages d'un DOCUMENT qu'il peint lui-même (garde, sommaire, récapitulatif) : la toile enregistrée dont les
    pages OUVRENT le document réuni (ses notes A3, à la suite, sont des documents à part). Le document entier quand
    aucune toile ne l'ouvre."""
    premieres = _textes_pages(pdf)
    for _toile, o in SAUVEES:
        tp = _textes_pages(o)
        if tp and premieres[:len(tp)] == tp and len(tp) < len(premieres):
            return o
    return pdf


# ------------------------------------------------------------------ le relevé ramené aux pages du PDF
def _textes_pages(octets):
    with pymupdf.open(stream=octets, filetype="pdf") as d:
        return [p.get_text("text") for p in d]


def pages_des_toiles(pdf, r):
    """Pour chaque page du PDF (1…n) : (rang de toile, page de la toile). La toile dont les octets SONT le PDF ; sinon
    (un document réuni) les toiles enregistrées dont les pages se retrouvent, dans l'ordre, dans celles du PDF."""
    for k in r.sauvees:
        if OCTETS.get(k) == pdf:
            n = len(_textes_pages(pdf))
            return {i + 1: (k, i + 1) for i in range(n)}
    final = _textes_pages(pdf)
    out, pos = {}, 0
    for k in r.sauvees:
        o = OCTETS.get(k)
        if not o:
            continue
        tp = _textes_pages(o)
        if final[pos:pos + len(tp)] == tp:
            for i in range(len(tp)):
                out[pos + i + 1] = (k, i + 1)
            pos += len(tp)
    return out


def releve_compact(pdf, r):
    pages = pages_des_toiles(pdf, r)
    inverse = {v: p for p, v in pages.items()}

    def page_de(x):
        return inverse.get((x["toile"], x["page"]))

    zones, renum = [], {}
    for i, z in enumerate(r.zones):
        p = page_de(z)
        if p is not None:
            renum[i] = len(zones)
            zones.append(dict(nom=z["nom"], page=p, rect=tuple(round(v, 2) for v in z["rect"])))
    textes = []
    for t in r.textes:
        p = page_de(t)
        if p is not None:
            textes.append((p, round(t["x"], 2), round(t["y"], 2), round(t["taille"], 3), round(t["largeur"], 2),
                           t["texte"], t["police"], renum.get(t["zone"], -1), round(t["dx"], 3), round(t["dy"], 3)))
    lignes = []
    for x in r.lignes:
        p = page_de(x)
        if p is not None:
            lignes.append(dict(x, page=p, zone=renum.get(x["zone"], -1), toile=None))
    tronques = list(r.tronques)
    return dict(pages=len(pages), zones=zones, textes=textes, lignes=lignes, replis=r.replis, tronques=tronques)


def coupures_vues(rel, pdf):
    """Les COUPURES VUES : la ligne i d'un repli posée, puis la ligne i+1 du MÊME repli posée au même x, plus bas, sur
    la même page — (sorte, page, x, y, taille, ligne, suite, zone, repli). Doc.wrap : par les textes posés (une ligne
    de repli est posée d'un coup) ; riche et formule : par les lignes posées ; paragraphe : par les lignes du PDF."""
    out = []
    replis = rel["replis"]
    # (1) Doc.wrap
    par_texte = {}
    for t in rel["textes"]:
        p, x, y, tl, w, s, f, z = t[:8]
        par_texte.setdefault(s, []).append((p, x, y, tl, f, z))
    for k, rp in enumerate(replis):
        if rp["sorte"] != "wrap" or len(rp["lignes"]) < 2:
            continue
        for i, (a, b) in enumerate(zip(rp["lignes"], rp["lignes"][1:])):
            for (p, x, y, tl, f, z) in par_texte.get(a, ()):
                if abs(tl - rp["taille"]) > 0.6 * rp["taille"]:
                    continue
                dessous = [(y - y2, x2, y2, z2) for (p2, x2, y2, tl2, f2, z2) in par_texte.get(b, ())
                           if p2 == p and abs(x2 - x) < 0.6 and 0.5 * tl <= y - y2 <= 2.6 * tl]
                if dessous:
                    out.append(("wrap", p, x, y, tl, a, b, z, k))
                    break
    # (2) riche et formule
    poses = {}
    for li in rel["lignes"]:
        if li["repli"] is not None and li["sorte"] in ("riche", "formule"):
            poses.setdefault((li["repli"], li["rang"]), []).append(li)
    for (k, i), ls in poses.items():
        suivantes = poses.get((k, i + 1), [])
        for a in ls:
            for b in suivantes:
                if b["page"] == a["page"] and 0 < a["y"] - b["y"] <= 3.2 * max(a["taille"], 1):
                    out.append((replis[k]["sorte"], a["page"], round(a["x"], 2), round(a["y"], 2), a["taille"],
                                replis[k]["lignes"][i], replis[k]["lignes"][i + 1], a["zone"], k))
                    break
            else:
                continue
            break
    # (3) paragraphe (platypus) : les lignes du PDF
    paras = [k for k, rp in enumerate(replis) if rp["sorte"] == "paragraphe"]
    if paras:
        with pymupdf.open(stream=pdf, filetype="pdf") as d:
            lignes_pdf = []
            for pg in d:
                for b in pg.get_text("dict")["blocks"]:
                    for ln in b.get("lines", []):
                        t = "".join(s["text"] for s in ln["spans"]).strip()
                        if t:
                            lignes_pdf.append((pg.number + 1, round(ln["bbox"][0], 1), round(ln["bbox"][3], 1), t,
                                               max(s["size"] for s in ln["spans"])))
        par_t = {}
        for p, x, yb, t, tl in lignes_pdf:
            par_t.setdefault(" ".join(t.split()), []).append((p, x, yb, tl))
        for k in paras:
            ls = [" ".join(x.split()) for x in replis[k]["lignes"]]
            for i, (a, b) in enumerate(zip(ls, ls[1:])):
                for (p, x, yb, tl) in par_t.get(a, ()):
                    if any(p2 == p and abs(x2 - x) < 1.0 and 0.5 * tl <= yb2 - yb <= 2.6 * tl
                           for (p2, x2, yb2, tl2) in par_t.get(b, ())):
                        out.append(("paragraphe", p, x, yb, tl, replis[k]["lignes"][i], replis[k]["lignes"][i + 1], -1, k))
                        break
    return out


def main():
    entrees_f, part, nparts, dossier = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    with open(entrees_f, "rb") as fh:
        entrees = pickle.load(fh)
    ids = sorted(entrees)[part::nparts]
    index = {}
    t00 = time.time()
    for ident0 in ids:
        e = entrees[ident0]
        for sans in CO.variantes(e):
            ident = ident0 + ("" if sans is None else (" · sans taux" if sans else " · avec taux"))
            meta = dict(id=ident, entree=ident0, genre=e["genre"], cible=e["cible"], sans=sans, source=e["source"],
                        nom=e.get("nom"), module=e.get("module_appelant") or e["cible"].split(":")[0],
                        origine=e.get("origine"), empreinte=e.get("empreinte"),
                        document=e["a3"] == CO.DOCUMENT)
            t0 = time.perf_counter()
            try:
                pdf, r = rendre(e, sans)
                if not pdf:
                    raise ValueError("aucun PDF rendu")
                rel = releve_compact(pdf, r)
                rel["coupures"] = coupures_vues(rel, pdf)
                nom = CO.nom_fichier(ident)
                with open(os.path.join(dossier, nom + ".pdf"), "wb") as fh:
                    fh.write(pdf)
                with open(os.path.join(dossier, nom + ".rel"), "wb") as fh:
                    fh.write(zlib.compress(pickle.dumps(rel, protocol=4), 6))
                meta.update(pages=rel["pages"], octets=len(pdf), sha1=hashlib.sha1(pdf).hexdigest())
            except Exception as err:  # noqa: BLE001
                meta["erreur"] = f"{type(err).__name__}: {str(err)[:300]}"
            meta["duree"] = round(time.perf_counter() - t0, 2)
            index[ident] = meta
    with open(os.path.join(dossier, f"index_{part}.json"), "w", encoding="utf-8") as fh:
        json.dump(index, fh, ensure_ascii=False, indent=0, sort_keys=True)
    print(f"RENDU part {part}/{nparts} : {len(index)} documents, {sum(1 for m in index.values() if m.get('erreur'))} "
          f"refus, {time.time() - t00:.0f} s", file=sys.stderr)
    os._exit(0)


if __name__ == "__main__":
    main()
