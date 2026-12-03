import json
import re
import urllib.request
import urllib.error
from utils import LLM_JUDGE, OLLAMA_URL, CLASSES, JUDGE, SEGMENTATION_JUDGE

RELATIONS = {
    "equivalente", "contraddizione", "complementare", "non correlato"
}

_ALIASES = {
    "contradditorio": "contraddizione", "contradditoria": "contraddizione", "contradiction": "contraddizione",
    "non correlati": "non correlato", "non correlata": "non correlato", "non correlati tra loro": "non correlato",
    "equivalent": "equivalente",
    "complementary": "complementare"
}

_CLASS_ALIASES = {
    "autosufficiente": "autonomo", "completo": "autonomo",
    "troncato": "parziale", "incompleto": "parziale"
}

_VERDICT_SCHEMA = {
    "type": "object",
    "properties": {
        "relazione": {
            "type": "string",
            "enum": sorted(RELATIONS)
        },
        "spiegazione": {
            "type": "string"
        }
    },
    "required": ["relazione", "spiegazione"]
}

class UnavailableJudge(RuntimeError):
    '''Ollama non è raggiungibile al momento oppure il modello non è stato scaricato.'''

# Return (classe, motivo): classe = "invalid" se la risposta non è usabile
def parsing_class(raw):
    try:
        obj = json.loads(raw)
    except (TypeError, ValueError):
        match = re.search(r"\{.*\}", raw or "", re.S)
        if not match:
            return "invalid", "risposta non JSON"
        try:
            obj = json.loads(match.group(0))
        except ValueError:
            return "invalid", "JSON non valido"
    if not isinstance(obj, dict) or not isinstance(obj.get("classe", obj.get("class")), str):
        return "invalid", "chiave 'classe' mancante"
    classe = obj.get("classe", obj.get("class")).strip().lower()
    classe = _CLASS_ALIASES.get(classe, classe)
    if classe not in CLASSES:
        return "invalid", f"classe non ammessa: {classe!r}"
    return classe, str(obj.get("motivo", obj.get("reason", "")))

# Return: (relazione, spiegazione): relazione = "invalid" quando la risposta non è utilizzabile
def parsing_verdict(raw):
    try:
        objects = json.loads(raw)
    except (TypeError, ValueError):
        match = re.search(r"\{.*\}", raw or "", re.S)
        if not match:
            return "invalid", "risposta non in formato JSON"

        try: 
            objects = json.loads(match.group(0))
        except ValueError:
            return "invalid", "oggetto JSON non valido"

    if not isinstance(objects, dict):
        return "invalid", "JSON non è un oggetto"

    relation = objects.get("relazione") or objects.get("relation")
    raw_explanation = objects.get("spiegazione") if objects.get("spiegazione") is not None else objects.get("explanation")
    explanation = str(raw_explanation).strip() if raw_explanation is not None else ""

    if not isinstance(relation, str):
        return "invalid", "la chiave relazione manca"

    relation = relation.strip().lower().replace("_", " ")
    relation = _ALIASES.get(relation, relation)
    if relation not in RELATIONS:
        return "invalid", f"la relazione non è ammessa: {relation!r}"

    return relation, explanation

# LLM per la valutazione della segmentazione
def classify_chunk(text, model = LLM_JUDGE, url = OLLAMA_URL, timeout = 120):
    payload = {
        "model": model,
        "stream": False,
        "format": "json",
        "options": {"temperature": 0},
        "messages": [
            {"role": "system", "content": SEGMENTATION_JUDGE},
            {"role": "user", "content": f"Frammento:\n{text[:1500]}"}
        ]
    }

    request = urllib.request.Request(url.rstrip("/") + "/api/chat", data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            data = json.load(response)
    except urllib.error.HTTPError as he:
        return "invalid", f"HTTP {he.code}: {he.reason}"
    except (urllib.error.URLError, ConnectionError) as ue:
        raise UnavailableJudge(f"Ollama non raggiungibile su {url}: {ue}") from ue
    except TimeoutError:
        return "invalid", "timeout"
    return parsing_class(data.get("message", {}).get("content", ""))

# LLM per la valutazione della coerenza informativa
def judge_pair(text_a, text_b, model = LLM_JUDGE, url = OLLAMA_URL, timeout = 120):
    payload = {
        "model": model,
        "stream": False,
        "format": _VERDICT_SCHEMA,
        "options": {
            "temperature": 0
        },
        "messages": [
            {"role": "system", "content": JUDGE},
            {"role": "user", "content": f"Testo A:\n{text_a}\n\nTesto B:\n{text_b}"}
        ]
    }

    request = urllib.request.Request(url.rstrip("/") + "/api/chat", data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            data = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as he:
        if he.code == 404:
            raise UnavailableJudge(f"Il modello {model} non è stato trovato su Ollama (http 404). Esegui: ollama pull {model}") from he
        return "invalid", f"HTTP {he.code}: {he.reason}"
    except urllib.error.URLError as ue:
        if isinstance(ue.reason, TimeoutError):
            return "invalid", "timeout"
        raise UnavailableJudge(f"Ollama non è raggiungibile su {url}: {ue}") from ue
    except TimeoutError:
        return "invalid", "timeout"

    return parsing_verdict(data.get("message", {}).get("content", ""))

def judgement_pairs(pairs, texts, model = LLM_JUDGE, url = OLLAMA_URL, progress = None, timeout = 120):
    judged = []
    total = len(pairs)
    for n, pair in enumerate(pairs, 1):
        relation, explanation = judge_pair(texts[pairs["i"]], texts[pairs["j"]], model, url, timeout)
        judged.append({
            **pairs, 
            "relazione": relation,
            "spiegazione": explanation
        })
        if progress:
            progress(n, total)
    return judged

