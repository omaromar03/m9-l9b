"""Linker P/R/F1 scoring."""
from linker.types import LinkResult, GoldSpan


def score(predictions: list[LinkResult], gold: list[GoldSpan]) -> dict:
    """Compute precision, recall, F1 over (node_id, type_label) tuples.

    Triple-stated methodology (verbatim in lab-spec.md, lab guide page, and
    this docstring):

    - Predictions are filtered to the gold span set (same doc_id, start, end)
      before scoring; predictions on spans absent from gold are dropped.
    - A span is a true positive iff the predicted (node_id, type_label)
      EXACTLY matches gold AND gold is non-NIL.
    - A prediction of a wrong (node_id, type_label) on a non-NIL gold is a
      false positive AND a false negative on that span.
    - A NIL prediction on a non-NIL gold is a false negative only.
    - A non-NIL prediction on a NIL gold is a false positive only.
    - A NIL prediction on a NIL gold is a true negative (not counted in
      precision or recall).
    - Aggregation is macro-average across documents (per-doc P/R/F1 averaged
      with equal weight per doc; docs with no gold spans are skipped).

    Returns {'precision': float, 'recall': float, 'f1': float}.
    """
    # Build gold index by (doc_id, start, end)
    gold_index: dict[tuple[str, int, int], GoldSpan] = {}
    docs_gold: dict[str, list[GoldSpan]] = {}
    for g in gold:
      key = (g.doc_id, g.start, g.end)
      gold_index[key] = g
      docs_gold.setdefault(g.doc_id, []).append(g)

    # Filter predictions to gold spans (drop preds for spans absent from gold)
    pred_index: dict[tuple[str, int, int], LinkResult] = {}
    for p in predictions:
      key = (p.doc_id, p.start, p.end)
      if key in gold_index:
        pred_index[key] = p

    per_doc_metrics = []
    for doc_id, gold_spans in docs_gold.items():
      TP = FP = FN = 0
      for g in gold_spans:
        key = (g.doc_id, g.start, g.end)
        p = pred_index.get(key)
        if g.gold_node_id is not None:
          # gold is non-NIL
          if p is not None and p.predicted_node_id is not None:
            # non-NIL prediction
            if p.predicted_node_id == g.gold_node_id and p.predicted_type_label == g.gold_type_label:
              TP += 1
            else:
              # wrong non-NIL prediction counts as both FP and FN
              FP += 1
              FN += 1
          else:
            # NIL prediction or missing -> FN only
            FN += 1
        else:
          # gold is NIL
          if p is not None and p.predicted_node_id is not None:
            # non-NIL prediction -> FP only
            FP += 1
          else:
            # NIL predicted on NIL gold -> TN-NIL (ignore)
            pass

      # compute per-doc P/R/F1 with 0/0 convention
      prec = TP / (TP + FP) if (TP + FP) > 0 else 0.0
      rec = TP / (TP + FN) if (TP + FN) > 0 else 0.0
      f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
      per_doc_metrics.append((prec, rec, f1))

    # Skip docs with no gold spans per contract
    if not per_doc_metrics:
      return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    # Macro-average
    n = len(per_doc_metrics)
    precision = sum(m[0] for m in per_doc_metrics) / n
    recall = sum(m[1] for m in per_doc_metrics) / n
    f1 = sum(m[2] for m in per_doc_metrics) / n
    return {"precision": precision, "recall": recall, "f1": f1}
