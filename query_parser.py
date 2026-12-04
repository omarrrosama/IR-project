"""Parse single-term, phrase, and quote-aware Boolean queries."""

from tokenizer import tokenize_query


def _split_boolean(query: str) -> tuple[list[str], list[str]]:
    """Split Boolean operators that occur outside quoted phrases."""
    clauses = []
    operators = []
    start = 0
    in_quotes = False
    i = 0

    while i < len(query):
        char = query[i]
        if char == '"':
            in_quotes = not in_quotes
            i += 1
            continue

        if not in_quotes:
            before_ok = i == 0 or query[i - 1].isspace()
            operator = None
            operator_end = i
            for candidate in ("AND", "OR"):
                candidate_end = i + len(candidate)
                after_ok = candidate_end <= len(query) and (
                    candidate_end == len(query) or query[candidate_end].isspace()
                )
                if before_ok and after_ok and query[i:candidate_end].upper() == candidate:
                    operator = candidate
                    operator_end = candidate_end
                    break

            if operator == "AND":
                remainder = query[operator_end:].lstrip()
                skipped = len(query[operator_end:]) - len(remainder)
                if remainder[:3].upper() == "NOT" and (
                    len(remainder) == 3 or remainder[3].isspace()
                ):
                    operator = "AND NOT"
                    operator_end += skipped + 3

            if operator:
                clauses.append(query[start:i].strip())
                operators.append(operator)
                start = operator_end
                i = operator_end
                continue
        i += 1

    if operators:
        clauses.append(query[start:].strip())
    return clauses, operators


def _parse_operand(raw_operand: str) -> str | None:
    """Return a normalized phrase/term, or None for malformed syntax."""
    operand = raw_operand.strip()
    if not operand:
        return None

    if '"' in operand:
        if not (operand.startswith('"') and operand.endswith('"') and operand.count('"') == 2):
            return None
        operand = operand[1:-1]

    tokens = tokenize_query(operand)
    return " ".join(tokens) if tokens else None


def parse_query(raw_query: str) -> dict:
    """Parse a raw user query into an execution-ready structure."""
    if not raw_query or not raw_query.strip():
        return {
            "type": "ERROR",
            "operands": [],
            "raw": raw_query or "",
            "error_message": "Query is empty. Please enter a search term.",
        }

    query = raw_query.strip()
    clauses, operators = _split_boolean(query)
    if operators:
        operands = [_parse_operand(clause) for clause in clauses]
        if any(operand is None for operand in operands):
            return {
                "type": "ERROR",
                "operands": [],
                "raw": query,
                "error_message": "Each Boolean operator must have a valid phrase or term on both sides.",
            }

        if "OR" in operators:
            query_type = "BOOLEAN_OR"
        elif "AND NOT" in operators:
            query_type = "BOOLEAN_AND_NOT"
        else:
            query_type = "BOOLEAN_AND"
        parsed = {
            "type": query_type,
            "operands": operands,
            "clauses": operands,
            "operators": operators,
            "raw": query,
        }
        if query_type == "BOOLEAN_AND_NOT":
            first_exclusion = operators.index("AND NOT")
            parsed["positive"] = " ".join(operands[:first_exclusion + 1])
            parsed["negative"] = " ".join(operands[first_exclusion + 1:])
        elif query_type == "BOOLEAN_AND":
            parsed["left"] = operands[0]
            parsed["right"] = operands[1]
        return parsed

    operand = _parse_operand(query)
    if operand is None:
        return {
            "type": "ERROR",
            "operands": [],
            "raw": query,
            "error_message": (
                f"Could not parse query: '{query}'. Supported formats: a term, a phrase, "
                '"phrase one" AND "phrase two", "phrase one" OR "phrase two", '
                'or "phrase one" AND NOT "phrase two".'
            ),
        }

    query_type = "SINGLE_TERM" if len(tokenize_query(operand)) == 1 and '"' not in query else "PHRASE"
    return {"type": query_type, "operands": [operand], "raw": query}


def describe_query(parsed: dict) -> str:
    """Return a readable description of a parsed query."""
    query_type = parsed.get("type", "UNKNOWN")
    if query_type == "SINGLE_TERM":
        return f"Single-term search for: '{parsed['operands'][0]}'"
    if query_type == "PHRASE":
        return f'Phrase search for: "{parsed["operands"][0]}"'
    if query_type == "BOOLEAN_AND":
        return f'Boolean AND across {len(parsed["operands"])} clauses'
    if query_type == "BOOLEAN_AND_NOT":
        return f'Boolean query with {len(parsed["operands"])} clauses'
    if query_type == "BOOLEAN_OR":
        return f'Boolean OR query across {len(parsed["operands"])} clauses'
    if query_type == "ERROR":
        return f"Query error: {parsed.get('error_message', 'Unknown error')}"
    return f"Unknown query type: {query_type}"
