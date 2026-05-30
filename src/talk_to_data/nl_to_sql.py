"""Natural language to SQL conversion helpers (placeholder).

This module should eventually call an LLM or use rule-based parsing to
convert user prompts into safe SQL queries. For now it returns a simple
placeholder query.
"""


def nl_to_sql(prompt: str) -> str:
    """Convert a natural language prompt into a SQL query string.

    Args:
        prompt: The user's natural language request.

    Returns:
        A SQL query string (placeholder implementation).
    """
    # TODO: replace with a proper NL->SQL implementation (LLM or templates)
    # Basic safe placeholder: return a simple SELECT from the applicants table
    return "SELECT id, age, income, defaulted FROM applicants LIMIT 100;"
