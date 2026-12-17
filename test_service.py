"""
Tests du service IA (traduction + chat de support + outils internes) avec un FAUX Groq : aucun appel réseau, aucune clé réelle.
    pip install fastapi httpx requests python-dotenv
    python test_service.py
"""
import json
import os
import sys
import tempfile
from pathlib import Path

os.environ["GROQ_API_KEY"] = "gsk_fake_test_key"
os.environ.pop("IA_INTERNAL_TOKEN", None)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import requests

calls: list = []
payloads: list = []
mode = {"v": "ok", "content": ""}


class FakeResp:
    def __init__(self, status, payload):
        self.status_code = status
        self._p = payload
        self.ok = status < 400
        self.text = str(payload)

    def json(self):
        return self._p


def fake_post(url, **kw):
    calls.append((url, kw.get("json", {}).get("model")))
    payloads.append(kw.get("json", {}))
    assert url.startswith("https://api.groq.com/"), f"appel inattendu: {url}"
    v = mode["v"]
    if v == "ok":
        content = mode["seq"].pop(0) if mode.get("seq") else (mode["content"] or "OK")
        return FakeResp(200, {"choices": [{"message": {"content": content}}]})
    if v == "rate_then_ok":
        return FakeResp(429, {"error": "rate"}) if len(calls) == 1 else FakeResp(200, {"choices": [{"message": {"content": "Bonjour"}}]})
    if v == "bad_key":
        return FakeResp(401, {"error": "invalid key"})
    if v == "removed":
        model = kw.get("json", {}).get("model")
        if model in ("openai/gpt-oss-120b", "openai/gpt-oss-20b"):
            return FakeResp(404, {"error": {"message": f"The model `{model}` does not exist"}})
        return FakeResp(200, {"choices": [{"message": {"content": "Bonjour"}}]})


def fake_get(url, **k):
    if url == "https://api.groq.com/openai/v1/models":
        return FakeResp(200, {"data": [{"id": "whisper-large-v3"}, {"id": "zzz-small"}, {"id": "newmodel-70b"}, {"id": "retired-x", "active": False}]})
    raise AssertionError(f"appel réseau GET inattendu: {url}")


requests.post = fake_post
requests.get = fake_get

import app as A
from fastapi.testclient import TestClient

A._translation_cache_path = lambda: Path(tempfile.gettempdir()) / "ia_cache_test.json"
if A._translation_cache_path().exists():
    A._translation_cache_path().unlink()

failures = 0


def check(label, cond, extra=""):
    global failures
    if cond:
        print("  OK ", label)
    else:
        failures += 1
        print("  KO ", label, extra)


HL = {
    "headline": "200 € retirés en 5 jours",
    "detail": "3 retraits confirmés, le plus gros : 120 €.",
    "figures": {"totalEur": 200, "count": 3, "biggestEur": 120},
}

with TestClient(A.app) as c:
    h = c.get("/health").json()
    check("health minimal", h["llm"] == {"provider": "groq", "configured": True} and "last_llm_error" not in h)

    mode["v"], mode["content"] = "ok", "Atteindre le niveau 150"
    r = c.post("/translate", json={"text": "player_reached_150_reachlevel", "target_lang": "fr"}).json()
    check("traduction via Groq", r["translated"] == "Atteindre le niveau 150" and r["source"] == "groq")
    n = len(calls)
    r = c.post("/translate", json={"text": "player_reached_150_reachlevel", "target_lang": "fr"}).json()
    check("traduction en cache", r["source"] == "cache" and len(calls) == n)

    mode["v"] = "rate_then_ok"; calls.clear()
    r = c.post("/translate", json={"text": "hello world", "target_lang": "fr"}).json()
    check("modèle de secours", r["translated"] == "Bonjour" and [m for _, m in calls] == ["openai/gpt-oss-120b", "openai/gpt-oss-20b"], calls)

    mode["v"] = "removed"; calls.clear(); payloads.clear()
    A._GROQ_DISCOVERY.update({"at": 0.0, "ids": []})
    r = c.post("/translate", json={"text": "good morning", "target_lang": "fr"}).json()
    check("modèles retirés : découverte automatique d'un modèle valide",
          r["translated"] == "Bonjour" and r["model"] == "newmodel-70b" and [m for _, m in calls] == ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "newmodel-70b"], (r, calls))
    check("gpt-oss : réflexion limitée et marge de jetons ; autre modèle : paramètre absent",
          payloads[0].get("reasoning_effort") == "low" and payloads[0]["max_tokens"] >= 256 and "reasoning_effort" not in payloads[2], payloads)
    A._GROQ_DISCOVERY.update({"at": 0.0, "ids": []})

    mode["v"] = "bad_key"; calls.clear()
    r = c.post("/translate", json={"text": "another text", "target_lang": "fr"}).json()
    check("clé refusée : texte d'origine, 1 essai", r["translated"] == "another text" and r["source"] == "fallback" and len(calls) == 1)

    check("routes supprimées", all(c.get(p).status_code in (404, 405) for p in ["/recommendations/x", "/personalization/x", "/offer-progress-notifications", "/llm-test"]))

    # --- ping ---
    A._PING_CACHE.update({"at": 0.0, "value": None})
    mode["v"], mode["content"] = "ok", "OK"; calls.clear()
    p = c.get("/internal/llm-ping").json()
    check("ping ok", p["ok"] is True and p["model"] == "openai/gpt-oss-120b" and p["cached"] is False, p)
    p2 = c.get("/internal/llm-ping").json()
    check("ping mis en cache (1 seul appel)", p2["cached"] is True and len(calls) == 1)
    A._PING_CACHE.update({"at": 0.0, "value": None}); mode["v"] = "bad_key"
    p3 = c.get("/internal/llm-ping").json()
    check("ping clé refusée", p3["ok"] is False and "401" in p3["error"], p3)

    # --- légendes ---
    def caption(content, hl=HL, **extra):
        mode["v"], mode["content"] = "ok", content
        return c.post("/internal/marketing-caption", json={"highlight": hl, "network": "instagram", "lang": "fr", **extra}).json()

    good = json.dumps({"headline": "200 € retirés cette semaine", "caption": "3 retraits confirmés, dont un de 120 €.", "hashtags": ["#GiftPlayz", "Communauté"]})
    r = caption(good)
    check("légende valide acceptée", r["source"] == "groq" and r["reason"] == "validated" and r["hashtags"] == ["GiftPlayz", "Communauté"], r)

    invented = json.dumps({"headline": "500 € retirés", "caption": "Un record.", "hashtags": ["GiftPlayz"]})
    r = caption(invented)
    check("chiffre inventé rejeté -> secours fixe", r["source"] == "fallback" and r["reason"].startswith("rejected: nombre") and "500" not in (r["headline"] + r["caption"] + " ".join(r["hashtags"])), r)

    brand = json.dumps({"headline": "200 € retirés", "caption": "Des cartes Amazon pour 120 €.", "hashtags": []})
    r = caption(brand)
    check("marque tierce rejetée", r["source"] == "fallback" and "marque" in r["reason"], r)

    promise = json.dumps({"headline": "200 € retirés", "caption": "Gains garantis, 3 retraits.", "hashtags": []})
    r = caption(promise)
    check("promesse de gain rejetée", r["source"] == "fallback" and "promesse" in r["reason"], r)

    r = caption("pas du json du tout")
    check("réponse non JSON -> secours", r["source"] == "fallback" and r["reason"] == "llm_not_json")

    r = caption(good, hl={"headline": "1 250 € retirés", "detail": "", "figures": {"totalEur": 1250.5}})
    # 200/120 ne sont plus dans les faits : doit être rejeté
    check("nombres vérifiés par rapport aux faits reçus", r["source"] == "fallback", r)

    # --- charte éditoriale (fichier réel du site) ---
    charter = json.load(open(r"C:\Users\smn02\giftplayz-rewards-hub\appwrite\shared\marketingCharter.json", encoding="utf-8"))
    payloads.clear()
    r = caption(good, charter=charter)
    sys_text = next((m["content"] for m in payloads[-1]["messages"] if m["role"] == "system"), "")
    check("charte : acceptée et transmise au modèle", r["source"] == "groq" and r["charter"] == charter["version"] and "CHARTE ÉDITORIALE" in sys_text and "Expressions INTERDITES" in sys_text, r)

    cases = {
        "promesse de revenu": {"headline": "200 € retirés", "caption": "Un complément de revenu, 3 retraits.", "hashtags": []},
        "urgence": {"headline": "200 € retirés", "caption": "Dernière chance de jouer, 3 retraits.", "hashtags": []},
        "emoji": {"headline": "200 € retirés", "caption": "3 retraits confirmés 🎉", "hashtags": []},
        "exclamations": {"headline": "200 € retirés !", "caption": "3 retraits confirmés !", "hashtags": []},
        "majuscules": {"headline": "200 € retirés", "caption": "3 RETRAITS CONFIRMÉS SUR LE SITE CETTE SEMAINE", "hashtags": []},
        "gain garanti": {"headline": "200 € retirés", "caption": "Des gains garantis, 3 retraits.", "hashtags": []},
    }
    for label, obj in cases.items():
        r = caption(json.dumps(obj), charter=charter)
        check(f"charte : {label} rejeté", r["source"] == "fallback" and r["reason"].startswith("rejected: charte"), r)

    ok_disclaimer = json.dumps({"headline": "200 € retirés", "caption": "3 retraits confirmés. Gains non garantis. Tu veux essayer ?", "hashtags": ["GiftPlayz"]})
    r = caption(ok_disclaimer, charter=charter)
    check("charte : « gains non garantis » reste permis", r["source"] == "groq", r)

    many = json.dumps({"headline": "200 € retirés", "caption": "3 retraits confirmés.", "hashtags": ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf"]})
    r = caption(many, charter=charter)
    check("charte : 5 hashtags au plus", r["source"] == "groq" and len(r["hashtags"]) == 5, r)

    r = caption(good, charter={"principles": "n'importe quoi", "hardRules": {"bannedPhrases": "x", "maxExclamations": "abc"}, "voice": 42})
    check("charte mal formée ignorée sans erreur", r["source"] == "groq", r)

    # --- leviers d'influence + journal de génération ---
    lv = [
        {"id": "preuve-sociale", "name": "Preuve sociale", "use": "Cite des totaux réels de la communauté.", "redLine": "Aucun chiffre inventé."},
        {"id": "unite", "name": "Unité", "use": "Parle de la communauté.", "redLine": "Pas de nous contre eux."},
    ]
    payloads.clear()
    r = caption(good, charter=charter, levers=lv)
    sys_text = next((m["content"] for m in payloads[-1]["messages"] if m["role"] == "system"), "")
    check("leviers : transmis au modèle avec leur ligne rouge", "LEVIERS D'INFLUENCE" in sys_text and "Preuve sociale" in sys_text and "LIGNE ROUGE: Aucun chiffre inventé." in sys_text, sys_text[-400:])
    check("leviers : renvoyés dans la réponse", r["levers"] == ["preuve-sociale", "unite"], r.get("levers"))
    tr = r["trace"]
    check("trace : prompts, sortie brute, modèle, durée, nombres autorisés",
          "CHARTE ÉDITORIALE" in tr["system"] and "Temps fort à annoncer" in tr["user"] and tr["raw"].startswith("{") and tr["model"] and isinstance(tr["ms"], int) and "200" in tr["numbersAllowed"] and tr["problem"] is None, tr)

    r = caption(json.dumps({"headline": "200 € retirés", "caption": "Tout le monde joue, 3 retraits.", "hashtags": []}), charter=charter, levers=lv)
    check("trace : le rejet est expliqué (faux « tout le monde »)", r["source"] == "fallback" and "tout le monde" in (r["trace"]["problem"] or "") and r["trace"]["raw"], r["trace"])

    r = caption(good, charter=charter, levers=[{"id": "x"}, "n'importe quoi", {"name": "A", "use": "u" * 900}, {"name": "B", "use": "b"}, {"name": "C", "use": "c"}])
    check("leviers mal formés ou trop nombreux : nettoyés (3 au plus)", r["source"] == "groq" and len(r["levers"]) <= 3, r.get("levers"))

    r = caption(good)
    check("sans leviers ni charte : fonctionne comme avant", r["source"] == "groq" and r["levers"] == [], r)

    # --- nombres écrits en lettres ---
    r = caption(json.dumps({"headline": "200 € retirés", "caption": "Douze retraits confirmés.", "hashtags": []}), charter=charter)
    check("nombre en lettres inventé rejeté (« douze »)", r["source"] == "fallback" and "lettres" in r["reason"], r)
    r = caption(json.dumps({"headline": "200 € retirés", "caption": "Trois retraits confirmés cette semaine.", "hashtags": []}), charter=charter)
    check("nombre en lettres présent dans les faits accepté (« trois »)", r["source"] == "groq", r)
    r = caption(json.dumps({"headline": "200 € retirés", "caption": "Un jeu tout neuf, trois retraits, 100 pour cent vérifiés.", "hashtags": []}), charter=charter)
    check("« tout neuf » et « pour cent » ne sont pas des nombres", "lettres" not in r["reason"], r["reason"])
    r = caption(json.dumps({"headline": "200 € retirés", "caption": "Mille joueurs nous rejoignent.", "hashtags": []}), charter=charter)
    check("« mille » inventé rejeté", r["source"] == "fallback", r)

    # --- tutoiement + une relance après rejet ---
    vous = json.dumps({"headline": "200 € retirés", "caption": "Découvrez 3 retraits confirmés et vos récompenses.", "hashtags": []})
    r = caption(vous, charter=charter)
    check("charte : vouvoiement rejeté (la charte demande le tutoiement)", r["source"] == "fallback" and "vouvoiement" in r["reason"], r)
    r = caption(vous, charter=charter, lang="en")
    check("tutoiement : ne concerne que le français", r["source"] == "groq" or "vouvoiement" not in r["reason"], r)
    mode["seq"] = [vous, good]; calls.clear()
    r = caption("", charter=charter)
    mode["seq"] = []
    check("relance : 1er texte rejeté, 2e accepté", r["source"] == "groq" and r["trace"]["attempts"] == 2 and len(calls) == 2, r["trace"])
    mode["seq"] = [vous, vous]; calls.clear()
    r = caption("", charter=charter)
    mode["seq"] = []
    check("relance : 2 rejets -> texte de secours, jamais plus de 2 appels", r["source"] == "fallback" and len(calls) == 2, (r["reason"], len(calls)))
    payloads.clear()
    r = caption(good, charter=charter, overlay={"kicker": "Ces 5 derniers jours", "sub": "3 retraits confirmés.", "cta": "Découvre comment retirer"})
    sys_text = next((m["content"] for m in payloads[-1]["messages"] if m["role"] == "system"), "")
    check("cohérence : la légende reçoit le texte déjà posé sur l'image", "TEXTE DÉJÀ POSÉ SUR L'IMAGE" in sys_text and "Découvre comment retirer" in sys_text and r["trace"]["imageText"], r["trace"].get("imageText"))

    # --- texte de l'image (surtitre, phrase d'appui, phrase d'appel) ---
    BASE = {"kicker": "Ces 5 derniers jours", "sub": "3 retraits confirmés.", "cta": "Découvre comment retirer"}
    lv1 = [lv[0]]

    def overlay(content, base=BASE, hl=HL, **extra):
        mode["v"], mode["content"], mode["seq"] = "ok", content, []
        return c.post("/internal/marketing-overlay", json={"highlight": hl, "base": base, "windowDays": 5, "charter": charter, "levers": lv1, **extra}).json()

    ov_ok = json.dumps({"kicker": "Sur 5 jours", "sub": "3 retraits confirmés sur le site.", "cta": "Rejoins-nous"})
    payloads.clear()
    r = overlay(ov_ok)
    sys_text = next((m["content"] for m in payloads[-1]["messages"] if m["role"] == "system"), "")
    user_text = next((m["content"] for m in payloads[-1]["messages"] if m["role"] == "user"), "")
    check("image : texte reformulé accepté", r["source"] == "groq" and r["kicker"] == "Sur 5 jours" and r["cta"] == "Rejoins-nous" and r["reason"] == "validated", r)
    check("image : base sûre, levier et ligne rouge transmis au modèle", "BASE SÛRE" in user_text and "Découvre comment retirer" in user_text and "LIGNE ROUGE: Aucun chiffre inventé." in sys_text, sys_text[-300:])
    check("image : journal (prompts, sortie brute, essais)", r["trace"]["attempts"] == 1 and r["trace"]["raw"].startswith("{") and "5" in r["trace"]["numbersAllowed"], r["trace"])

    bad_cases = {
        "nombre inventé": {"kicker": "Sur 5 jours", "sub": "999 retraits confirmés.", "cta": "Rejoins-nous"},
        "faux compte à rebours": {"kicker": "Sur 5 jours", "sub": "3 retraits confirmés.", "cta": "Dernière chance, compte à rebours"},
        "vouvoiement": {"kicker": "Sur 5 jours", "sub": "3 retraits confirmés.", "cta": "Rejoignez-nous, vous allez aimer"},
        "exclamation": {"kicker": "Sur 5 jours", "sub": "3 retraits confirmés.", "cta": "Rejoins-nous !"},
        "emoji": {"kicker": "Sur 5 jours 🎉", "sub": "3 retraits confirmés.", "cta": "Rejoins-nous"},
        "marque tierce": {"kicker": "Sur 5 jours", "sub": "3 retraits, cartes Amazon.", "cta": "Rejoins-nous"},
        "gain garanti": {"kicker": "Sur 5 jours", "sub": "Gains garantis.", "cta": "Rejoins-nous"},
        "trop long": {"kicker": "Sur 5 jours", "sub": "x" * 140, "cta": "Rejoins-nous"},
        "cta vide": {"kicker": "Sur 5 jours", "sub": "3 retraits confirmés.", "cta": ""},
    }
    for label, obj in bad_cases.items():
        r = overlay(json.dumps(obj))
        check(f"image : {label} rejeté -> texte de base conservé", r["source"] == "fallback" and r["kicker"] == BASE["kicker"] and r["cta"] == BASE["cta"] and r["reason"].startswith("rejected"), r)

    mode["v"], mode["content"], mode["seq"] = "ok", "", [json.dumps(bad_cases["nombre inventé"]), ov_ok]; calls.clear()
    r = c.post("/internal/marketing-overlay", json={"highlight": HL, "base": BASE, "windowDays": 5, "charter": charter, "levers": lv1}).json()
    mode["seq"] = []
    check("image : relance après rejet (2 appels, 2e accepté)", r["source"] == "groq" and r["trace"]["attempts"] == 2 and len(calls) == 2, r["trace"])

    # --- plusieurs versions du texte de l'image ---
    def three(items, **extra):
        mode["v"], mode["content"], mode["seq"] = "ok", json.dumps({"versions": items}), []
        return c.post("/internal/marketing-overlay", json={"highlight": HL, "base": BASE, "windowDays": 5, "charter": charter, "levers": lv1, "count": 3, **extra}).json()

    v1 = {"kicker": "Sur 5 jours", "sub": "3 retraits confirmés sur le site.", "cta": "Rejoins-nous"}
    v2 = {"kicker": "Cette semaine", "sub": "Trois retraits ont été confirmés.", "cta": "Vois les retraits confirmés"}
    v3 = {"kicker": "En bref", "sub": "3 retraits confirmés.", "cta": "Lance une partie"}
    payloads.clear()
    r = three([v1, v2, v3])
    sys_text = next((m["content"] for m in payloads[-1]["messages"] if m["role"] == "system"), "")
    check("versions : 3 versions valides renvoyées", r["source"] == "groq" and [v["kicker"] for v in r["variants"]] == ["Sur 5 jours", "Cette semaine", "En bref"], r.get("variants"))
    check("versions : la 1re sert de texte principal", r["kicker"] == "Sur 5 jours" and r["cta"] == "Rejoins-nous", r)
    check("versions : la consigne demande des formulations différentes", "3 VERSIONS" in sys_text and '"versions"' in sys_text, sys_text[-300:])

    r = three([v1, {**v2, "sub": "999 retraits confirmés."}, {**v3, "cta": "Dernière chance, compte à rebours"}])
    check("versions : seules les versions valides sont gardées", r["source"] == "groq" and len(r["variants"]) == 1 and len(r["trace"]["rejected"]) >= 2 and r["trace"]["attempts"] == 2, r["trace"])
    check("versions : les rejets sont expliqués dans le journal", any("nombre" in x["problem"] for x in r["trace"]["rejected"]) and r["trace"]["count"] == 3, r["trace"]["rejected"])

    r = three([v1, v1, dict(BASE)])
    check("versions : doublons et copie de la base écartés", len(r["variants"]) == 1, r["variants"])

    r = three([{**v1, "cta": "Rejoins-nous !"}, {**v2, "cta": ""}])
    check("versions : aucune valide -> texte de base, variants vide", r["source"] == "fallback" and r["variants"] == [] and r["kicker"] == BASE["kicker"], r)

    mode["v"], mode["content"], mode["seq"] = "ok", "", [json.dumps({"versions": [{**v1, "sub": "999 retraits."}]}), json.dumps({"versions": [v1, v2]})]; calls.clear()
    r = c.post("/internal/marketing-overlay", json={"highlight": HL, "base": BASE, "windowDays": 5, "charter": charter, "levers": lv1, "count": 2}).json()
    mode["seq"] = []
    check("versions : relance si aucune version valide", r["source"] == "groq" and len(r["variants"]) == 2 and r["trace"]["attempts"] == 2 and len(calls) == 2, r["trace"])

    r = three([v1, v2, v3], count=9)
    check("versions : 3 au maximum", len(r["variants"]) <= 3, r.get("variants"))
    r = overlay(ov_ok)
    check("versions : sans count -> une seule version, ancien format accepté", r["source"] == "groq" and len(r["variants"]) == 1 and r["variants"][0]["kicker"] == "Sur 5 jours", r)

    # --- les versions doivent vraiment différer (base, entre elles), nombres bien écrits ---
    echo_cinq = {"kicker": "Ces cinq derniers jours", "sub": "3 retraits confirmés.", "cta": "Découvre comment retirer"}
    r = overlay(json.dumps(echo_cinq))
    check("diversité : « cinq » à la place de « 5 » n'est pas une nouvelle version", r["source"] == "fallback" and "trop proche" in r["reason"], r["reason"])
    r = three([v1, {"kicker": "Sur 5 jours", "sub": "Trois retraits confirmés sur le site.", "cta": "Rejoins-nous aussi"}, v3])
    check("diversité : deux versions presque identiques -> la 2e est jetée", len(r["variants"]) == 2 and any("trop proche d'une autre" in x["problem"] for x in r["trace"]["rejected"]), r["trace"]["rejected"])
    r = three([v1, v2, v3])
    kickers = {v["kicker"] for v in r["variants"]}
    ctas = {v["cta"] for v in r["variants"]}
    check("diversité : 3 versions = 3 surtitres et 3 phrases d'appel différents", len(kickers) == 3 and len(ctas) == 3, r["variants"])
    mode["v"], mode["content"], mode["seq"] = "ok", "", [json.dumps({"versions": [v1, dict(BASE), {**v1, "cta": "Rejoins-nous donc"}]}), json.dumps({"versions": [v1, v2, v3]})]; calls.clear()
    r = c.post("/internal/marketing-overlay", json={"highlight": HL, "base": BASE, "windowDays": 5, "charter": charter, "levers": lv1, "count": 3}).json()
    mode["seq"] = []
    check("diversité : s'il manque des versions, une relance les complète (3 au final)", len(r["variants"]) == 3 and r["trace"]["attempts"] == 2 and len(calls) == 2, (len(r["variants"]), r["trace"]["attempts"]))
    big = {"kicker": "Sur la semaine", "sub": "6700 points distribués.", "cta": "Vois les retraits confirmés"}
    hl_big = {"headline": "6 700 points distribués", "detail": "", "figures": {"points": 6700}}
    r = overlay(json.dumps(big), hl=hl_big, base={"kicker": "Ces 5 derniers jours", "sub": "6 700 points distribués.", "cta": "Découvre comment retirer"})
    check("nombres : 6700 est remis en « 6 700 »", r["source"] == "groq" and "6 700 points" in r["sub"], r)
    year = {"kicker": "Sur la semaine", "sub": "Dispo depuis 2026.", "cta": "Vois les retraits confirmés"}
    r = overlay(json.dumps(year), hl={"headline": "Nouveau", "detail": "En ligne en 2026", "figures": {}})
    check("nombres : une année n'est pas coupée", r["source"] == "groq" and "2026" in r["sub"], r)
    payloads.clear(); overlay(ov_ok)
    sys_text2 = next((m["content"] for m in payloads[-1]["messages"] if m["role"] == "system"), "")
    check("prompt : écrire AUTREMENT que la base, nombres en chiffres", "AUTREMENT" in sys_text2 and "en chiffres" in sys_text2 and "reformule-la" not in sys_text2, sys_text2[:600])

    # --- fiche de rédaction : le texte doit dire quoi faire, pas seulement rapporter ---
    BRIEF = {"message": "De nouveaux joueurs ont rejoint GiftPlayz : le lecteur peut faire pareil, gratuitement.", "cta": "Rejoins-les gratuitement", "avoid": "Ne compare pas à la période précédente si le nombre n'est pas en hausse."}
    payloads.clear()
    r = overlay(ov_ok, brief=BRIEF)
    sys_text3 = next((m["content"] for m in payloads[-1]["messages"] if m["role"] == "system"), "")
    check("fiche : message, action attendue et « à éviter » transmis au modèle", "FICHE DE RÉDACTION" in sys_text3 and "Rejoins-les gratuitement" in sys_text3 and "période précédente" in sys_text3, sys_text3[-500:])
    check("fiche : le modèle sait qu'il écrit le texte du bouton et ce que ça change pour le lecteur", "texte du BOUTON" in sys_text3 and "CE QUE ÇA CHANGE POUR LE LECTEUR" in sys_text3 and "QUOI FAIRE" in sys_text3, sys_text3[:900])
    payloads.clear()
    overlay(ov_ok)
    sys_text4 = next((m["content"] for m in payloads[-1]["messages"] if m["role"] == "system"), "")
    check("fiche : sans fiche, aucun bloc ajouté (ancien format accepté)", "FICHE DE RÉDACTION" not in sys_text4)
    for label, cta in {
        "« Clique ici »": "Clique ici",
        "« En savoir plus »": "En savoir plus",
        "« Rejoins la communauté »": "Rejoins la communauté",
        "« Viens jeter un œil »": "Viens jeter un œil",
        "un seul mot": "Joue",
        "répète le surtitre": "Sur 5 jours",
        "plus long que le bouton (34)": "Découvre comment retirer ton argent tout de suite",
    }.items():
        r = overlay(json.dumps({"kicker": "Sur 5 jours", "sub": "3 retraits confirmés sur le site.", "cta": cta}))
        check(f"phrase d'appel : {label} est rejetée -> texte de base conservé", r["source"] == "fallback" and r["cta"] == BASE["cta"] and r["reason"].startswith("rejected"), (r["reason"], r.get("trace", {}).get("problem")))
    r = overlay(json.dumps({"kicker": "Sur 5 jours", "sub": "3 retraits confirmés sur le site.", "cta": "Lance la roue du jour"}))
    check("phrase d'appel : une action précise (verbe + objet) est acceptée", r["source"] == "groq" and r["cta"] == "Lance la roue du jour", r)
    r = overlay(json.dumps({"kicker": "Sur 5 jours", "sub": "x" * 97, "cta": "Lance la roue du jour"}))
    check("phrase d'appui : plus de 96 caractères rejetée (elle doit tenir sur 2 lignes)", r["source"] == "fallback", r["reason"])
    payloads.clear()
    caption(good, charter=charter, brief=BRIEF)
    cap_sys = next((m["content"] for m in payloads[-1]["messages"] if m["role"] == "system"), "")
    check("légende : reçoit la fiche et doit finir sur l'action du bouton", "FICHE DE RÉDACTION" in cap_sys and "se terminer sur une invitation" in cap_sys, cap_sys[-600:])

    r = overlay("pas du json")
    check("image : réponse non JSON -> texte de base", r["source"] == "fallback" and r["reason"] == "llm_not_json" and r["sub"] == BASE["sub"], r)
    check("image : sans base refusé (400)", c.post("/internal/marketing-overlay", json={"highlight": HL, "base": {}}).status_code == 400)
    check("image : highlight vide refusé (400)", c.post("/internal/marketing-overlay", json={"highlight": {}, "base": BASE}).status_code == 400)

    mode["v"] = "ok"
    bad = c.post("/internal/marketing-caption", json={"highlight": {}})
    check("highlight vide refusé (400)", bad.status_code == 400)

    # --- jeton interne ---
    os.environ["IA_INTERNAL_TOKEN"] = "secret-test"
    check("jeton requis quand défini", c.get("/internal/llm-ping").status_code == 401 and c.post("/internal/marketing-caption", json={"highlight": HL}).status_code == 401)
    A._PING_CACHE.update({"at": 0.0, "value": None}); mode["v"], mode["content"] = "ok", "OK"
    check("jeton valide accepté", c.get("/internal/llm-ping", headers={"x-internal-token": "secret-test"}).status_code == 200)
    os.environ.pop("IA_INTERNAL_TOKEN", None)

paths = sorted(r.path for r in A.app.routes if hasattr(r, "methods") and not r.path.startswith(("/openapi", "/docs", "/redoc")))
check("routes exposées", paths == ["/health", "/internal/llm-ping", "/internal/marketing-caption", "/internal/marketing-overlay", "/support/chat", "/translate"], paths)
print("\nTOUT OK" if not failures else f"\n{failures} échec(s)")
sys.exit(1 if failures else 0)
