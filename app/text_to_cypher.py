import logging
import re
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from app.config import get_settings
from app.llm import get_chat_model
from app.stores import get_neo4j_driver


logger = logging.getLogger("text_to_cypher")


GRAPH_SCHEMA_DESCRIPTION = """\
Node labels and properties:
- Supplier(id, name, country, tier, lead_time_weeks, risk_rating, is_primary)
- Component(id, name, material, unit_cost_usd)
- SubAssembly(id, name)
- Product(id, name, program, monthly_demand_units)

Relationships:
- (Supplier)-[:SUPPLIES {is_primary}]->(Component)
- (Supplier)-[:ALTERNATE_FOR]->(Supplier)
- (Component)-[:USED_IN]->(SubAssembly)
- (SubAssembly)-[:ASSEMBLED_INTO]->(Product)

ID format (CRITICAL):
- All ids are stored UPPERCASE with a dash separator, format <LETTERS>-<DIGITS>:
    Component:   'HS-003', 'CF-002', 'TR-001'
    SubAssembly: 'HA-10',  'WA-200'
    Product:     (real ids from this dataset — query if unsure)
    Supplier:    'SUP-001', 'SUP-002', 'SUP-007'
- Neo4j string comparison is CASE-SENSITIVE. If the user types an id in any other
  case or omits the dash (e.g. 'hs003', 'hs-003', 'Hs-003', 'HS003'), exact-equality
  matching will return 0 rows.
- For ANY id lookup where the user-typed id may not be in canonical form, use
  case-insensitive regex with an optional dash:
    WHERE c.id =~ '(?i)hs-?003'
  This matches 'HS-003', 'hs-003', 'HS003', 'hs003', 'Hs-003', etc.
- Names are mixed-case too; for name searches always use `toLower(n.name) CONTAINS toLower('...')`.

Other notes:
- All ids are strings.
- risk_rating is one of: low | medium | high.
- tier is integer 1 or 2.
- is_primary is boolean.
"""


CYPHER_GEN_SYSTEM = """You generate Cypher queries for a Neo4j 5.x graph.

STRICT RULES:
- READ-ONLY ONLY. You may use: MATCH, OPTIONAL MATCH, WITH, WHERE, RETURN, ORDER BY,
  LIMIT, UNION, UNWIND, CASE.
- NEVER use: CREATE, DELETE, DETACH, MERGE, SET, REMOVE, DROP, LOAD CSV, FOREACH,
  or any procedure that writes data.
- Only use the labels, relationships, and properties declared in the schema below.
- Always alias return fields with `AS` so output keys are clear.
- Always include `LIMIT 50` unless the user explicitly requests fewer rows.
- Return ONLY the Cypher query. No markdown fences, no commentary.

ID MATCHING (very common failure mode — read carefully):
- Stored ids are UPPERCASE with a dash (e.g. 'HS-003'). User-typed ids may be lowercase
  ('hs-003'), missing the dash ('hs003', 'HS003'), or mixed case. EXACT EQUALITY
  (`c.id = 'hs003'`) will return 0 rows in those cases.
- For ANY id lookup where the user's id might not be canonical, ALWAYS use:
    WHERE c.id =~ '(?i)<letters>-?<digits>'
  Examples:
    user types "hs003"  → WHERE c.id =~ '(?i)hs-?003'
    user types "wa200"  → WHERE p.id =~ '(?i)wa-?200'
    user types "HA-10"  → WHERE sa.id =~ '(?i)ha-?10'

SCHEMA:
{schema}
"""


CYPHER_GEN_USER_FIRST = """User question:
{query}
"""


CYPHER_GEN_USER_RETRY = """User question:
{query}

Your previous attempts failed. Read each error carefully and produce a corrected query.

DIAGNOSTIC HINTS:
- If a prior attempt "returned 0 rows" for an id lookup, the id casing or dash is
  almost certainly the cause. Switch to case-insensitive regex with optional dash:
    WHERE c.id =~ '(?i)hs-?003'
- If a prior attempt failed on a name match, use `toLower(n.name) CONTAINS toLower(...)`.
- Do NOT repeat the same WHERE clause as a prior failed attempt — that will produce
  the same 0 rows.

{prior_attempts}

Return ONLY the corrected Cypher.
"""


DENY_PATTERNS = [
    r"\bCREATE\b",
    r"\bDELETE\b",
    r"\bDETACH\b",
    r"\bMERGE\b",
    r"\bSET\b",
    r"\bREMOVE\b",
    r"\bDROP\b",
    r"\bLOAD\s+CSV\b",
    r"\bFOREACH\b",
]


def strip_markdown_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        lines = [ln for ln in text.split("\n") if not ln.strip().startswith("```")]
        text = "\n".join(lines).strip()
    return text


def is_readonly_cypher(cypher: str) -> tuple[bool, str | None]:
    upper = cypher.upper()
    for pattern in DENY_PATTERNS:
        if re.search(pattern, upper):
            return False, f"forbidden keyword matching /{pattern}/"
    if not re.search(r"\b(MATCH|WITH|CALL|UNWIND)\b", upper):
        return False, "no MATCH/WITH/CALL/UNWIND clause found"
    return True, None


@dataclass
class CypherAttempt:
    attempt: int
    cypher: str
    error: str | None = None
    rows_returned: int | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"attempt": self.attempt, "cypher": self.cypher}
        if self.error is not None:
            out["error"] = self.error
        if self.rows_returned is not None:
            out["rows_returned"] = self.rows_returned
        return out


@dataclass
class CypherRun:
    status: str
    attempts: list[CypherAttempt] = field(default_factory=list)
    cypher: str | None = None
    rows: list[dict[str, Any]] | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "status": self.status,
            "attempts": [a.to_dict() for a in self.attempts],
        }
        if self.cypher is not None:
            out["cypher"] = self.cypher
        if self.rows is not None:
            out["rows"] = self.rows
        return out


def _format_prior(attempts: list[CypherAttempt]) -> str:
    parts = []
    for a in attempts:
        parts.append(
            f"--- Attempt {a.attempt} ---\nCypher:\n{a.cypher}\n"
            f"Outcome: {a.error or 'returned 0 rows'}"
        )
    return "\n\n".join(parts)


async def generate_cypher(query: str, prior_attempts: list[CypherAttempt]) -> str:
    llm = get_chat_model()
    if prior_attempts:
        user_msg = CYPHER_GEN_USER_RETRY.format(
            query=query, prior_attempts=_format_prior(prior_attempts)
        )
    else:
        user_msg = CYPHER_GEN_USER_FIRST.format(query=query)
    messages = [
        SystemMessage(content=CYPHER_GEN_SYSTEM.format(schema=GRAPH_SCHEMA_DESCRIPTION)),
        HumanMessage(content=user_msg),
    ]
    response = await llm.ainvoke(messages)
    raw = response.content if hasattr(response, "content") else str(response)
    return strip_markdown_fences(raw)


async def execute_cypher(cypher: str) -> list[dict[str, Any]]:
    settings = get_settings()
    driver = get_neo4j_driver()
    async with driver.session(database=settings.neo4j_database) as session:
        result = await session.run(cypher)
        return [record.data() async for record in result]


async def text_to_cypher_with_retries(
    query: str,
    max_retries: int = 3,
) -> CypherRun:
    attempts: list[CypherAttempt] = []
    for n in range(1, max_retries + 1):
        cypher = await generate_cypher(query, attempts)
        logger.info("[t2c] attempt %d cypher: %s", n, cypher.replace("\n", " "))

        readonly_ok, reason = is_readonly_cypher(cypher)
        if not readonly_ok:
            logger.warning("[t2c] attempt %d safety reject: %s", n, reason)
            attempts.append(
                CypherAttempt(attempt=n, cypher=cypher, error=f"safety check failed: {reason}")
            )
            continue

        try:
            rows = await execute_cypher(cypher)
        except Exception as exc:
            error_msg = f"{type(exc).__name__}: {exc}"
            logger.warning("[t2c] attempt %d exec error: %s", n, error_msg)
            attempts.append(CypherAttempt(attempt=n, cypher=cypher, error=error_msg))
            continue

        if not rows:
            logger.info("[t2c] attempt %d executed but returned 0 rows", n)
            attempts.append(
                CypherAttempt(attempt=n, cypher=cypher, error="query returned 0 rows", rows_returned=0)
            )
            continue

        attempts.append(CypherAttempt(attempt=n, cypher=cypher, rows_returned=len(rows)))
        logger.info("[t2c] attempt %d success (%d rows)", n, len(rows))
        return CypherRun(status="ok", attempts=attempts, cypher=cypher, rows=rows)

    logger.error("[t2c] failed after %d attempts", max_retries)
    return CypherRun(status="failed_after_retries", attempts=attempts)
