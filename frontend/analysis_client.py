"""Keep uploads on the configured backend and retain only fields used by the UI."""

import requests


def _rows(rows, fields):
    if not isinstance(rows, list):
        raise ValueError("Invalid extraction")
    result = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Invalid extraction row")
        selected = {key: value for key, value in row.items() if key in fields}
        for key, value in selected.items():
            if key == "value" and type(value) in (float, int):
                continue
            if value is not None and not isinstance(value, str):
                raise ValueError("Invalid extraction field")
        result.append(selected)
    return result


def analyze(upload, backend_url, *, mode="explanation"):
    # Original filenames can contain the patient's full name.
    filename = "document.png" if upload.type == "image/png" else "document.jpg"
    with requests.Session() as client:
        # Keep document bytes off system proxies and ignore .netrc credentials.
        client.trust_env = False
        response = client.post(
            f"{backend_url}/api/analyze",
            params={"mode": mode} if mode != "explanation" else None,
            files={"file": (filename, upload.getvalue(), upload.type)},
            allow_redirects=False,
            # Allow for two extraction attempts, an explanation, and form/OCR work.
            timeout=(5, 610),
        )
    response.raise_for_status()
    if response.status_code != 200:  # raise_for_status accepts redirects.
        raise ValueError("Unexpected status")

    data = response.json()
    if not isinstance(data, dict):
        raise ValueError("Invalid response")
    explanation, structured = data.get("explanation"), data.get("structured")
    if not isinstance(explanation, str) or not explanation.strip() or not isinstance(structured, dict):
        raise ValueError("Invalid analysis")
    doc_type = structured.get("document_type", "other")
    if not isinstance(doc_type, str):
        raise ValueError("Invalid document type")

    return {
        "explanation": explanation,
        "mode": mode,
        "structured": {
            "document_type": doc_type,
            "findings": _rows(
                structured.get("findings", []),
                {"parameter", "value", "unit", "reference_range", "status"},
            ),
            "medications": _rows(
                structured.get("medications", []), {"name", "dosage", "frequency"}
            ),
        },
        "retrieved_materials": _rows(
            data.get("retrieved_materials") or [], {"term", "source", "source_url"}
        ),
    }
