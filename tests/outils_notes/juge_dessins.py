# -*- coding: utf-8 -*-
"""Le JUGE des textes qui se touchent, se cachent ou se coupent (lot DH, G1) — écrit UNE fois, indépendant de toute
règle de placement (``rdm/placement.py``, à venir, K1.1) : il juge ce que l'œil voit, sur la lecture du PDF
(``lecture_pdf`` : l'encre de chaque lettre, sa visibilité, la zone de chaque texte, l'occultation).

LES FAUTES :
- ENCRE COMMUNE à deux textes de plus de ``ENCRE_DESSIN`` (0,05 pt), quand l'un des deux au moins est un texte de
  dessin ;
- deux textes de DESSIN COLLÉS : côte à côte à moins d'1/6 de leur taille (``COTE_A_COTE``), ou l'un sur l'autre à
  moins de ``DESSUS`` (0,5 pt) — en dessous, deux étiquettes se lisent comme un seul mot (« comprimée27,71 ») ;
- (un DOUBLÉ — le même texte posé deux fois au même point — est UN texte pour l'œil : ``double``) ;
- deux AUTRES textes (calcul, cartouche…) qui se RECOUVRENT de plus de ``RECOUVREMENT`` (0,5 pt) — les indices et les
  opérateurs d'une formule se serrent à 0,15 de la taille sans se recouvrir ;
- une LETTRE COUPÉE par une découpe (le texte est dans le PDF, l'œil ne le voit pas, ou à moitié : « axe neutre ») ;
- un texte VISIBLE À MOINS DE 85 % (``VISIBLE``) : un fond, une pastille, un trait peints après lui en cachent plus de
  15 % (« dy = 2 » sous le fond de « r = 6 » : 57 %) — une étiquette de DESSIN, et (constat de relecture du 16/12/2026)
  tout autre texte, de calcul ou de cartouche ; mesurable seulement pour un texte qui ne partage son encre avec aucun
  autre : sinon l'encre de l'autre est dans sa boîte (« r = 18 », lisible, posé sur « R = 35 kN » qu'il cache, se
  lirait caché à 22 %), et la faute est déjà celle de la paire ;
- un texte d'une autre zone POSÉ SUR LE CARTOUCHE (son encre entre dans le cadre du cartouche de plus de 0,5 pt) ;
- un texte du cartouche HORS DE SA CASE (lot DH, étape 5 ; reliquats 22 et 60 : « ÉCHELLE DE L'ÉLÉVATION » sortait de la
  sienne de 5,2 pt) : le kit déclare chaque case (une zone « cartouche » par case), et l'encre n'en sort pas de plus de
  0,5 pt.
Un DOUBLÉ (le même texte peint deux fois au même point : les plans des notes SAF) est jugé UNE fois, sur l'union de ses
copies : la plus visible l'emporte (constat de relecture du 16/12/2026 : une copie peinte sous un fond comptait caché
alors que la seconde, peinte par-dessus, se lit). Les textes dont l'occultation n'a pu être mesurée sont COMPTÉS et
nommés (``non_mesurees``), jamais tus."""
ENCRE_DESSIN = 0.05
COTE_A_COTE = 1.0 / 6.0
DESSUS = 0.5
RECOUVREMENT = 0.5
VISIBLE = 0.85
DANS_CARTOUCHE = 0.5


def _texte(e):
    """Le texte d'une étiquette tel qu'un registre l'écrit (celui d'un cartouche : son empreinte)."""
    from outils_notes.registre import masque
    t = e["texte"].strip()
    return masque(t) if e["zone"] == "cartouche" else t


def _paire_texte(a, b):
    x, y = sorted((_texte(a), _texte(b)))
    return f"« {x} » / « {y} »"


def double(a, b):
    """Le même texte posé deux fois AU MÊME POINT, à la même taille (un DOUBLÉ : les plans des notes SAF peignent chaque
    repère en noir puis en couleur, exactement dessus) : l'œil n'en voit qu'un — ce n'est pas deux textes qui se
    touchent."""
    oa, ob = a.get("origine"), b.get("origine")
    return (a["texte"].strip() == b["texte"].strip() and abs(a["taille"] - b["taille"]) < 0.01 and oa and ob
            and abs(oa[0] - ob[0]) < 0.05 and abs(oa[1] - ob[1]) < 0.05 and a.get("sens") == b.get("sens"))


def _doubles(E):
    """{indice: premier indice de son doublé} : chaque texte peint deux fois au même point renvoie à sa première copie."""
    par = {}
    for i, e in enumerate(E):
        o = e.get("origine")
        if not e["texte"].strip() or not o:
            continue
        par.setdefault((e["texte"].strip(), round(e["taille"], 2), round(o[0], 1), round(o[1], 1), tuple(e.get("sens") or ())),
                       []).append(i)
    tete = {}
    for ids in par.values():
        for i in ids:
            for j in ids:
                if j < i and double(E[i], E[j]):
                    tete[i] = tete.get(j, j)
                    break
    return tete


def fautes(doc):
    """Les fautes d'un document du corpus : [(motif, texte, page, où)]."""
    from outils_notes.registre import masque
    out = []
    for p in doc.lecture:
        E = p["etiquettes"]
        tete = _doubles(E)
        partagee = set()                  # les textes qui partagent leur encre avec un autre (``mesurable``)
        for i, j, cote, dessus, recouv in p["paires"]:
            a, b = E[i], E[j]
            if not a["texte"].strip() or not b["texte"].strip() or double(a, b):
                continue
            if recouv > ENCRE_DESSIN:
                partagee.update((i, j))
            da, db = a["zone"] == "dessin", b["zone"] == "dessin"
            t = min(a["taille"], b["taille"])
            motif = None
            if (da or db) and recouv > ENCRE_DESSIN:
                motif = "encre commune à deux textes"
            elif da and db and cote is not None and 0 <= cote < COTE_A_COTE * t:
                motif = "textes de dessin collés côte à côte"
            elif da and db and dessus is not None and 0 <= dessus < DESSUS:
                motif = "textes de dessin collés l'un sur l'autre"
            elif not (da or db) and recouv > RECOUVREMENT:
                motif = "textes qui se recouvrent"
            if motif:
                t = _paire_texte(a, b)
                out.append((motif, masque(t) if "cartouche" in (a["zone"], b["zone"]) else t, p["n"],
                            tuple(a["boite"] or ()) + tuple(b["boite"] or ())))
        # un doublé : UNE étiquette, la plus visible de ses copies (le moins caché, le moins coupé)
        groupes = {}
        for k, e in enumerate(E):
            groupes.setdefault(tete.get(k, k), []).append(k)
        cartouches = [r for _k, nom, r in p["zones"] if nom == "cartouche"]
        for k0, ks in sorted(groupes.items()):
            e = E[k0]
            if not e["texte"].strip():
                continue
            coupees = min((E[k]["coupees"] for k in ks), key=len)
            parts = [E[k]["cachee"] for k in ks if E[k]["cachee"] is not None and k not in partagee]
            cachee = min(parts) if parts else None
            # (le texte d'un cartouche ne sort pas : son empreinte le remplace — un texte caché se mesure désormais
            #  hors des dessins aussi, cartouche compris)
            t = f"« {_texte(e)} »"
            t = masque(t) if e["zone"] == "cartouche" else t
            if coupees:
                out.append(("lettre coupée par une découpe", t, p["n"], e["boite"]))
            if cachee is not None and cachee > 1 - VISIBLE:
                motif = ("étiquette de dessin cachée à plus de 15 %" if e["zone"] == "dessin"
                         else "texte caché à plus de 15 % (hors dessin)")
                out.append((motif, t, p["n"], e["boite"]))
            case = next((r for k, _nom, r in p["zones"] if k == e.get("zone_k")), None) if e["zone"] == "cartouche" else None
            if case is not None and e["boite"]:
                (x0, y0, x1, y1), (cx0, cy0, cx1, cy1) = e["boite"], case
                if max(cx0 - x0, x1 - cx1, cy0 - y0, y1 - cy1) > DANS_CARTOUCHE:
                    out.append(("texte hors de sa case", t, p["n"], e["boite"]))
            if e["zone"] != "cartouche" and e["boite"]:
                x0, y0, x1, y1 = e["boite"]
                for (cx0, cy0, cx1, cy1) in cartouches:
                    if min(x1, cx1) - max(x0, cx0) > DANS_CARTOUCHE and min(y1, cy1) - max(y0, cy0) > DANS_CARTOUCHE:
                        out.append(("texte posé sur le cartouche", f"« {_texte(e)} »", p["n"], e["boite"]))
                        break
    return out


# LA TAILLE des textes de dessin (lot DH, étape 5) : ce qu'imprime une note se lit sur papier. Le plus petit texte de dessin de
# chaque GENRE ne descend pas sous ce plancher (pt) : il ne fait que monter. SIX points partout (décision du 19/12/2026 :
# « Textes lisibles à l'impression ») — ou ce que le genre imprimait déjà de mieux. UN genre reste dessous, dit dans la mesure
# datée (docs/site/mesures/2026-12-24_dessins_des_notes.md) : les fondations de grue, dont la note imprime les schémas de
# l'écran à l'échelle de leur place. Un INDICE se lit avec son symbole (0,70 de son corps, comme dans les formules) : à part.
PLUS_PETIT = {"age": 6.0, "armatures": 6.0, "assemblages": 6.0, "bois": 6.0, "catalogue": 6.0, "corniere": 6.0, "dalle": 6.0, "donnees_beton": 6.0,
              "enrobage": 6.0, "flambement": 6.0, "fondation_grue": 4.5, "garde_corps": 6.0,
              "kit": 6.0, "plancher": 6.0, "poutre": 6.0, "profil": 7.0, "saf": 7.0, "sections": 6.0, "sol": 6.0, "soudures": 6.9,
              "taux": 6.0}
INDICE = (0.55, 0.80)                 # la taille d'un indice, en part de celle du symbole qu'il suit


def _est_indice(e, E):
    """``e`` suit-il, plus petit et abaissé, un autre texte du dessin (« b_p ») ?"""
    x0, y0 = e["origine"]
    ux, uy = e.get("sens") or (1.0, 0.0)
    for b in E:
        if b is e or b["zone"] != "dessin" or not b["boite"] or not INDICE[0] * b["taille"] <= e["taille"] <= INDICE[1] * b["taille"]:
            continue
        # (le long de la ligne d'écriture : l'indice part au bout de l'encre du symbole ; en travers : un peu plus bas)
        dx, dy = x0 - b["origine"][0], y0 - b["origine"][1]
        long_, bas = dx * ux + dy * uy, dy * ux - dx * uy
        etendue = max((b["boite"][2] - b["boite"][0]) * abs(ux), (b["boite"][3] - b["boite"][1]) * abs(uy))
        if -0.1 * b["taille"] <= long_ - etendue <= 0.35 * b["taille"] and 0.05 * b["taille"] < abs(bas) < 0.45 * b["taille"]:
            return True
    return False


def plus_petit(doc):
    """(taille, texte, page) du plus petit texte des dessins d'un document, ses indices mis à part ; None sans dessin."""
    out = None
    for p in doc.lecture:
        E = [e for e in p["etiquettes"] if e["zone"] == "dessin" and e["texte"].strip() and e["boite"]]
        for e in sorted(E, key=lambda e: e["taille"]):
            if out is not None and e["taille"] >= out[0]:
                break
            if not _est_indice(e, E):
                out = (e["taille"], e["texte"].strip(), p["n"])
                break
    return out


def non_mesurees(doc):
    """Les textes dont l'occultation n'a pu être mesurée (ni par les pixels, ni par la géométrie) : [(page, texte, zone)]
    — dits par la garde, jamais tus."""
    out = []
    for p in doc.lecture:
        for e in p["etiquettes"]:
            if e.get("mesure") == "non mesurable" and e["texte"].strip():
                out.append((p["n"], _texte(e), e["zone"]))
    return out


CORRECTIONS = {"profil": "K1.1", "corniere": "K1.2", "assemblages": "K1.4", "soudures": "K1.3", "garde_corps": "K1.5"}


def correction(doc, motif):
    """La correction du plan qui retirera la faute (selon le module de la note) ; « hors plan » quand le plan n'en prévoit
    pas (plancher, dalle, sections, fondations de grue, bois : motifs vus, code non relu — à planifier). Un texte caché
    HORS d'un dessin (constat de relecture du 16/12/2026 : un texte de calcul recouvert, par exemple l'indice de f_z barré
    par le trait du radical de la ligne suivante) n'est pas l'affaire de la règle de placement des dessins (K1.x) :
    « hors plan », à ajouter au plan."""
    if "hors dessin" in motif:
        return "hors plan"
    return CORRECTIONS.get(genre(doc), "hors plan")


def genre(doc):
    g = doc.meta["genre"]
    if g == "cas":
        t = " ".join(ln[4] for ln in doc.lecture[0]["lignes"][:30]).lower() if doc.lecture else ""
        return "garde_corps" if "garde-corps" in t else ("plancher" if "plancher" in t else "soudures")
    return g
