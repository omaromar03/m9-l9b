"""Disambiguation: pick a single candidate, or abstain (NIL).

Inputs to disambiguate():
  - candidates_ : the list returned by linker.candidates.candidates()
  - ner_label   : the spaCy NER label of the span (e.g., "ORG", "GPE", "FOOD")
  - doc_resolved: the list of LinkResult records already resolved in this
                  document (in document order). Used for co-occurrence
                  signal — a candidate that connects (1 hop in Cypher) to
                  an already-resolved entity is more likely correct.

Required signals (any subset whose combination cleanly resolves the
candidate set, in priority order):
  (a) Length-1 candidate list -> resolved-unique.
  (b) Type compatibility via NER_LABEL_TO_KG_TYPE -> resolved-by-type
      when exactly one candidate matches the allowed labels.
  (c) Hierarchical type compatibility via [:SUBCLASS_OF*0..] -> e.g.,
      a candidate of label :Cuisine resolves when ner_label is "FOOD"
      because :Cuisine is reachable under the type-compatible umbrella.
      reason token = "resolved-by-hierarchy".
  (d) Co-occurrence with doc_resolved entities via 1-hop Cypher MATCH:
      among the surviving candidates, prefer the one with the highest
      neighbour overlap. reason token = "resolved-by-context".
  (e) None of the above resolve -> (None, "nil-no-candidates") when
      candidates_ is empty, else (None, "nil-ambiguous").

Returns: (chosen_candidate_dict_or_None, reason_token).
"""


# NER label -> set of KG labels that are directly type-compatible.
# Learner extends this table for the full evaluation set; two seed entries
# are provided as exemplars.
NER_LABEL_TO_KG_TYPE: dict[str, set[str]] = {
    "PERSON": {"Author"},
    "ORG": {"Author"},
    # Extend mapping for dev/test labels.
    # GPE spans (e.g., "Italy") map to cuisines in this domain.
    "GPE": {"Cuisine"},
    # FOOD is an umbrella that can refer to either a Cuisine or an Ingredient.
    "FOOD": {"Cuisine", "Ingredient"},
    "INGREDIENT": {"Ingredient"},
    "TECHNIQUE": {"Technique"},
}


def disambiguate(
    driver,
    candidates_: list[dict],
    ner_label: str,
    doc_resolved: list,
) -> tuple[dict | None, str]:
    """Return (chosen_candidate_or_None, reason_token).

    See the module docstring for the required signals and reason tokens.

    Implementation guidance:
      - Handle the trivial cases first (empty list, length-1 list).
      - Apply the NER_LABEL_TO_KG_TYPE filter. If exactly one candidate
        survives, return it with reason "resolved-by-type".
      - For the hierarchical case, the load-bearing Cypher shape is:
            MATCH (c:Entity {id: $cand_id})
            MATCH (c)-[:SUBCLASS_OF*0..]->(ancestor:Entity)
            RETURN collect(labels(ancestor)) AS ancestor_labels
        Then check whether ancestor labels intersect the type-compatible
        set. The "*0.." length means the candidate itself counts as a
        depth-0 ancestor, so a direct match resolves here too.
      - For co-occurrence, MATCH a 1-hop neighbourhood from each candidate
        and count how many doc_resolved node ids appear in it. Highest
        count wins; ties fall through to "nil-ambiguous".
    """
    # 1. Empty
    if not candidates_:
        return None, "nil-no-candidates"

    # 2. Length-1
    if len(candidates_) == 1:
        return candidates_[0], "resolved-unique"

    # Determine type-compatible set from NER label (may be absent)
    type_set = NER_LABEL_TO_KG_TYPE.get(ner_label)

    # 3. Type filter: candidates whose labels intersect type_set
    if type_set:
        type_survivors = [c for c in candidates_ if any(l in type_set for l in c.get("labels", []))]
        if len(type_survivors) == 1:
            return type_survivors[0], "resolved-by-type"

    # 4. Hierarchical traversal: check ancestors' labels for intersection
    if type_set:
        hierarchy_survivors = []
        query = (
            "MATCH (c:Entity {id: $cand_id}) "
            "MATCH (c)-[:SUBCLASS_OF*0..]->(ancestor:Entity) "
            "RETURN collect(labels(ancestor)) AS ancestor_labels"
        )
        with driver.session() as session:
            for c in candidates_:
                rows = list(session.run(query, cand_id=c["id"]))
                # rows[0]["ancestor_labels"] is a list of lists
                if rows:
                    ancestor_label_lists = rows[0]["ancestor_labels"] or []
                    # flatten
                    ancestor_labels = {lab for lst in ancestor_label_lists for lab in lst}
                    if ancestor_labels & type_set:
                        hierarchy_survivors.append(c)
        if len(hierarchy_survivors) == 1:
            return hierarchy_survivors[0], "resolved-by-hierarchy"

    # 5. Co-occurrence with already-resolved document entities
    resolved_ids = [r.predicted_node_id for r in doc_resolved if r.predicted_node_id]
    if resolved_ids:
        best = None
        best_score = -1
        tie = False
        query = (
            "MATCH (c:Entity {id: $cand_id})-[]-(neighbor:Entity) "
            "WHERE neighbor.id IN $resolved_ids "
            "RETURN count(neighbor) AS overlap"
        )
        with driver.session() as session:
            for c in candidates_:
                rows = list(session.run(query, cand_id=c["id"], resolved_ids=resolved_ids))
                overlap = rows[0]["overlap"] if rows else 0
                if overlap > best_score:
                    best = c
                    best_score = overlap
                    tie = False
                elif overlap == best_score:
                    tie = True
        if best is not None and best_score > 0 and not tie:
            return best, "resolved-by-context"

    # 6. No signal resolved uniquely
    return None, "nil-ambiguous"
