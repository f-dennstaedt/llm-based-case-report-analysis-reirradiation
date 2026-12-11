"""Reproduce validation metrics and corpus selection from the frozen study data."""

from collections import Counter
import csv
import json
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "outputs"
sys.path.insert(0, str(ROOT / "extraction"))
from binary_protocol import COMPARISON, compile_topics


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def binary_metrics(pairs):
    counts = Counter(pairs)
    tp, tn, fp, fn = (counts[pair] for pair in [
        ("TRUE", "TRUE"), ("FALSE", "FALSE"), ("FALSE", "TRUE"), ("TRUE", "FALSE")
    ])
    covered = tp + tn + fp + fn
    positive = sum(count for (ref, _), count in counts.items() if ref == "TRUE")
    n = len(pairs)
    return {
        "n": n, "covered": covered, "missing_prediction": n - covered,
        "positive_reference": positive, "TP": tp, "TN": tn, "FP": fp, "FN": fn,
        "response_coverage": ratio(covered, n), "accuracy_complete": ratio(tp + tn, covered),
        "accuracy_all_reference": ratio(tp + tn, n), "precision": ratio(tp, tp + fp),
        "recall_complete": ratio(tp, tp + fn), "f1_complete": ratio(2 * tp, 2 * tp + fp + fn),
        "recall_all_reference": ratio(tp, positive),
    }


def reviewer_metrics(pairs):
    n = len(pairs)
    if not n:
        return {"paired_reviewers": 0, "reviewer_agreement": None, "kappa": None}
    agreement = sum(a == b for a, b in pairs) / n
    a_true = sum(a == "TRUE" for a, _ in pairs) / n
    b_true = sum(b == "TRUE" for _, b in pairs) / n
    expected = a_true * b_true + (1 - a_true) * (1 - b_true)
    return {"paired_reviewers": n, "reviewer_agreement": agreement,
            "kappa": ratio(agreement - expected, 1 - expected)}


def wilson(k, n):
    if not n:
        return None
    z = 1.95996398454
    p = k / n
    denominator = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denominator
    radius = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denominator
    return [max(0., center - radius), min(1., center + radius)]


def normalized(value):
    return re.sub(r"\s+", "", value).upper()


def number(value):
    return float(value.replace(",", ".")) if re.fullmatch(r"\d+(?:[.,]\d+)?", value) else None


def exact_match(reference, prediction):
    a, b = number(reference), number(prediction)
    return normalized(reference) == normalized(prediction) or (
        a is not None and b is not None and abs(a - b) < 1e-6
    )


def bootstrap(pairs_by_abstract):
    keys = ("accuracy_complete", "accuracy_all_reference", "precision",
            "recall_complete", "f1_complete", "response_coverage")
    estimates = {key: [] for key in keys}
    rng = np.random.default_rng(20261103)
    n = len(pairs_by_abstract)
    for _ in range(2000):
        metrics = binary_metrics([pair for i in rng.integers(0, n, n) for pair in pairs_by_abstract[i]])
        for key in keys:
            if metrics[key] is not None:
                estimates[key].append(metrics[key])
    return {key: np.percentile(values, [2.5, 97.5]).tolist() if values else None
            for key, values in estimates.items()}


def main():
    topics = json.loads((ROOT / "extraction/topics.json").read_text(encoding="utf-8"))
    fields = read_csv(DATA / "field_dictionary.csv")
    by_id = {row["uuid"]: f"Q{row['field']}" for row in fields}
    criteria = {topic["id"]: (rule, {d for d, _ in COMPARISON.findall(topic["condition"])})
                for topic, rule, _ in compile_topics(topics)}

    def applicable(uuid, values):
        rule, parents = criteria[uuid]
        if not rule:
            return True
        answers = {parent: values[by_id[parent]] for parent in parents}
        return eval(rule, {"__builtins__": {}}, {"answers": answers}) and all(
            applicable(parent, values) for parent in parents
        )

    def eligible(record):
        return all(record[f"Q{i}"] == "TRUE" for i in range(1, 5))

    model = read_csv(DATA / "model_predictions.csv")
    annotations = read_csv(DATA / "validation_labels.csv")
    assert len(model) == len({row["PMID"] for row in model}) == 5728
    assert len(annotations) == 6100
    references = {}
    reviewers = {}
    for row in annotations:
        key = f"Q{row['field']}"
        references.setdefault(row["PMID"], {})[key] = row["reference"]
        reviewers[row["PMID"], key] = (row["reviewer_a"], row["reviewer_b"])
    model_by_pmid = {row["PMID"]: row for row in model}
    assert len(references) == 100 and references.keys() <= model_by_pmid.keys()
    source_counts = Counter()
    selected = []
    descriptive_values = []
    for prediction in model:
        pmid = prediction["PMID"]
        source = "Adjudicated reference" if pmid in references else "DeepInfra"
        row = references.get(pmid, prediction)
        if eligible(row):
            source_counts[source] += 1
            descriptive_values.append(row)
            selected.append({"PMID": pmid, "year": prediction["year"], "source": source,
                             **{key: row[key] if applicable(uuid, row) else ""
                                for uuid, key in by_id.items()}})
    pairs_by_abstract = [[] for _ in references]
    all_reviewer_pairs = []
    boolean_rows = []
    nonboolean_rows = []
    for field in fields:
        key = f"Q{field['field']}"
        uuid = field["uuid"]
        pairs = []
        initial = []
        for i, (pmid, values) in enumerate(references.items()):
            reference = values[key]
            prediction = model_by_pmid[pmid][key]
            if field["type"] == "Value List":
                if applicable(uuid, values) and reference in ("TRUE", "FALSE"):
                    pairs.append((reference, prediction))
                    pairs_by_abstract[i].append((reference, prediction))
                a, b = reviewers[pmid, key]
                if a in ("TRUE", "FALSE") and b in ("TRUE", "FALSE"):
                    initial.append((a, b))
            elif applicable(uuid, values) and reference not in ("", "NA", "NR", "NS"):
                pairs.append((reference, prediction))
        if field["type"] == "Value List":
            boolean_rows.append({**field, **binary_metrics(pairs), **reviewer_metrics(initial)})
            all_reviewer_pairs.extend(initial)
        else:
            matches = sum(exact_match(a, b) for a, b in pairs)
            nonboolean_rows.append({**field, "n_reference_values": len(pairs),
                                    "n_returned": sum(bool(b) for _, b in pairs),
                                    "n_matches": matches, "exact_match": ratio(matches, len(pairs))})

    pooled = binary_metrics([pair for pairs in pairs_by_abstract for pair in pairs])
    pooled.update(reviewer_metrics(all_reviewer_pairs))
    pooled["bootstrap_95ci"] = bootstrap(pairs_by_abstract)
    screening = binary_metrics([
        ("TRUE" if eligible(reference) else "FALSE",
         "TRUE" if eligible(model_by_pmid[pmid]) else "FALSE")
        for pmid, reference in references.items()
    ])
    screening["wilson_95ci"] = {
        "accuracy": wilson(screening["TP"] + screening["TN"], screening["n"]),
        "precision": wilson(screening["TP"], screening["TP"] + screening["FP"]),
        "recall": wilson(screening["TP"], screening["positive_reference"]),
    }
    total = pooled["n"] + sum(row["n_reference_values"] for row in nonboolean_rows)
    matches = pooled["TP"] + pooled["TN"] + sum(row["n_matches"] for row in nonboolean_rows)
    descriptive = []
    for field in boolean_rows:
        key = f"Q{field['field']}"
        values = [row[key] for row in descriptive_values if applicable(field["uuid"], row)]
        true, false = values.count("TRUE"), values.count("FALSE")
        descriptive.append({"field": field["field"], "applicable_n": len(values),
                            "true": true, "false": false, "unresolved": len(values) - true - false,
                            "corpus_n": len(selected), "true_percent_corpus": 100 * true / len(selected),
                            "true_percent_applicable": 100 * true / len(values) if values else None})
    summary = {
        "n_extraction": len(model), "source_counts": source_counts,
        "flow_hybrid": {"reirradiation": len(selected)},
        "end_to_end_screen": screening, "overall_binary": pooled,
        "all_types": {"reference_n": total, "matches": matches, "exact_match": matches / total},
    }
    OUT.mkdir(exist_ok=True)
    write_csv(OUT / "selected_corpus.csv", selected)
    write_csv(OUT / "binary_per_field.csv", boolean_rows)
    write_csv(OUT / "nonbinary_per_field.csv", nonboolean_rows)
    write_csv(OUT / "hybrid_descriptive.csv", descriptive)
    (OUT / "results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"{len(selected)} eligible reports. Overall exact agreement: {matches}/{total} ({matches/total:.1%}).")


if __name__ == "__main__":
    main()
