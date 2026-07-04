from __future__ import annotations

import json
import subprocess
import tempfile
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from app.db import connect, rows_to_dicts
from app.text import split_tags


NEO4J_CONTAINER = "release-openspg-neo4j"
NEO4J_USER = "neo4j"
NEO4J_PASSWORD = "neo4j@openspg"


def cypher_string(value) -> str:
    return json.dumps("" if value is None else str(value), ensure_ascii=False)


def cypher_list(values: list[str]) -> str:
    return "[" + ", ".join(cypher_string(value) for value in values) + "]"


def build_cypher() -> str:
    with connect() as conn:
        cases = rows_to_dicts(
            conn.execute(
                """
                SELECT external_id, title, organization, regulator, region, decision_date,
                       violation_type, tags, penalty_amount, penalty_action, law_basis,
                       related_case_ids, content
                FROM cases
                ORDER BY external_id
                """
            ).fetchall()
        )

    lines = [
        "MATCH (n:InsuranceCase) DETACH DELETE n;",
        "MATCH (n:RiskTag) DETACH DELETE n;",
        "MATCH (n:LawBasis) DETACH DELETE n;",
        "MATCH (n:Regulator) DETACH DELETE n;",
        "MATCH (n:Region) DETACH DELETE n;",
        "MATCH (n:InsuranceOrganization) DETACH DELETE n;",
        "CREATE CONSTRAINT insurance_case_id IF NOT EXISTS FOR (c:InsuranceCase) REQUIRE c.external_id IS UNIQUE;",
        "CREATE CONSTRAINT risk_tag_name IF NOT EXISTS FOR (t:RiskTag) REQUIRE t.name IS UNIQUE;",
        "CREATE CONSTRAINT law_basis_name IF NOT EXISTS FOR (l:LawBasis) REQUIRE l.name IS UNIQUE;",
        "CREATE CONSTRAINT regulator_name IF NOT EXISTS FOR (r:Regulator) REQUIRE r.name IS UNIQUE;",
        "CREATE CONSTRAINT region_name IF NOT EXISTS FOR (r:Region) REQUIRE r.name IS UNIQUE;",
        "CREATE CONSTRAINT organization_name IF NOT EXISTS FOR (o:InsuranceOrganization) REQUIRE o.name IS UNIQUE;",
    ]

    for case in cases:
        tags = split_tags(case.get("tags", ""))
        related_ids = split_tags(case.get("related_case_ids", ""))
        lines.append(
            "MERGE (c:InsuranceCase {external_id: "
            + cypher_string(case["external_id"])
            + "}) SET "
            + ", ".join(
                [
                    "c.title = " + cypher_string(case["title"]),
                    "c.decision_date = " + cypher_string(case["decision_date"]),
                    "c.violation_type = " + cypher_string(case["violation_type"]),
                    "c.penalty_amount = " + str(float(case.get("penalty_amount") or 0)),
                    "c.penalty_action = " + cypher_string(case["penalty_action"]),
                    "c.content = " + cypher_string(case["content"]),
                    "c.tags = " + cypher_list(tags),
                ]
            )
            + ";"
        )
        for tag in tags + split_tags(case.get("violation_type", "")):
            lines.append(
                "MATCH (c:InsuranceCase {external_id: "
                + cypher_string(case["external_id"])
                + "}) MERGE (t:RiskTag {name: "
                + cypher_string(tag)
                + "}) MERGE (c)-[:HAS_RISK_TAG]->(t);"
            )
        for label, prop, rel in [
            ("LawBasis", case.get("law_basis", ""), "HAS_LAW_BASIS"),
            ("Regulator", case.get("regulator", ""), "PUNISHED_BY"),
            ("Region", case.get("region", ""), "IN_REGION"),
            ("InsuranceOrganization", case.get("organization", ""), "PUNISHES_ORGANIZATION"),
        ]:
            if prop:
                lines.append(
                    "MATCH (c:InsuranceCase {external_id: "
                    + cypher_string(case["external_id"])
                    + f"}}) MERGE (n:{label} {{name: "
                    + cypher_string(prop)
                    + f"}}) MERGE (c)-[:{rel}]->(n);"
                )
        for related_id in related_ids:
            lines.append(
                "MATCH (c:InsuranceCase {external_id: "
                + cypher_string(case["external_id"])
                + "}) MERGE (r:InsuranceCase {external_id: "
                + cypher_string(related_id)
                + "}) MERGE (c)-[:RELATED_TO]->(r);"
            )

    lines.append("MATCH (c:InsuranceCase) WITH count(c) AS insurance_cases MATCH ()-[r]->() RETURN insurance_cases, count(r) AS graph_edges;")
    return "\n".join(lines) + "\n"


def run_cypher(cypher: str) -> str:
    with tempfile.NamedTemporaryFile("w", suffix=".cypher", encoding="utf-8", delete=False) as file:
        file.write(cypher)
        host_path = Path(file.name)
    container_path = "/tmp/insurance_cases.cypher"
    try:
        subprocess.run(["docker", "cp", str(host_path), f"{NEO4J_CONTAINER}:{container_path}"], check=True)
        result = subprocess.run(
            [
                "docker",
                "exec",
                NEO4J_CONTAINER,
                "cypher-shell",
                "-u",
                NEO4J_USER,
                "-p",
                NEO4J_PASSWORD,
                "--format",
                "plain",
                "-f",
                container_path,
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout
    finally:
        host_path.unlink(missing_ok=True)


def main() -> None:
    output = run_cypher(build_cypher())
    print(output.strip())


if __name__ == "__main__":
    main()
