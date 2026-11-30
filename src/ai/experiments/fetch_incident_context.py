
import json
import math
import re
from collections import Counter

import ollama
from sqlalchemy import text

from src.ingestion.db_connection import engine


# ============================================================
# STEP 1: RETRIEVE INCIDENT RECORDS FROM POSTGRESQL
# ============================================================

query = text("""
    SELECT
        incident_hour,
        affected_datasets,
        total_predicted_anomalies,
        affected_services,
        service_details
    FROM analytics.ai_incident_context
    ORDER BY total_predicted_anomalies DESC
    LIMIT :record_limit;
""")

print("\nConnecting to PostgreSQL...")

with engine.connect() as connection:
    result = connection.execute(
        query,
        {"record_limit": 5}
    )

    records = result.mappings().all()

incident_context = [
    dict(record) for record in records
]

if not incident_context:
    print("No incident records found.")
    raise SystemExit(1)

print(f"\nIncident records retrieved: {len(incident_context)}")


# ============================================================
# STEP 2: NORMALIZE THE INCIDENT DATA
# ============================================================

# PostgreSQL JSONB normally returns Python objects.
# This also handles the case where service_details is a JSON string.

for incident in incident_context:

    service_details = incident["service_details"]

    if isinstance(service_details, str):
        service_details = json.loads(service_details)

    if not isinstance(service_details, list):
        raise ValueError(
            "Unexpected service_details format. "
            "Expected a list of dataset records."
        )

    incident["service_details"] = service_details


# ============================================================
# STEP 3: CALCULATE VERIFIED STATISTICS
# ============================================================

dataset_occurrences = Counter()
dataset_anomaly_totals = Counter()

dataset_metrics = {}

for incident in incident_context:

    for service in incident["service_details"]:

        dataset = service["dataset"]

        anomaly_count = int(service["anomalies"])
        peak_value = float(service["peak_value"])
        anomaly_score = float(
            service["highest_anomaly_score"]
        )

        dataset_occurrences[dataset] += 1

        dataset_anomaly_totals[dataset] += anomaly_count

        if dataset not in dataset_metrics:

            dataset_metrics[dataset] = {
                "maximum_peak_value": float("-inf"),
                "highest_anomaly_score": float("-inf")
            }

        dataset_metrics[dataset]["maximum_peak_value"] = max(
            dataset_metrics[dataset]["maximum_peak_value"],
            peak_value
        )

        dataset_metrics[dataset]["highest_anomaly_score"] = max(
            dataset_metrics[dataset]["highest_anomaly_score"],
            anomaly_score
        )


# Round floating-point metrics for consistent reporting.

for dataset in dataset_metrics:

    dataset_metrics[dataset]["maximum_peak_value"] = round(
        dataset_metrics[dataset]["maximum_peak_value"],
        2
    )

    dataset_metrics[dataset]["highest_anomaly_score"] = round(
        dataset_metrics[dataset]["highest_anomaly_score"],
        4
    )


verified_statistics = {

    "records_analyzed": len(incident_context),

    "total_predicted_anomalies": sum(
        dataset_anomaly_totals.values()
    ),

    "dataset_occurrences": dict(dataset_occurrences),

    "dataset_anomaly_totals": dict(dataset_anomaly_totals)

}


print("\n========== VERIFIED STATISTICS ==========")

print(
    json.dumps(
        verified_statistics,
        indent=4
    )
)


# ============================================================
# STEP 4: BUILD THE VERIFIED EVIDENCE REGISTRY
# ============================================================

evidence_registry = {}

# Overall statistics

evidence_registry["E001"] = {

    "type": "overall_statistic",

    "description": "Total predicted anomalies",

    "value": verified_statistics[
        "total_predicted_anomalies"
    ]

}


# Dataset-level statistics

evidence_id = 2

for dataset, anomaly_count in dataset_anomaly_totals.items():

    evidence_key = f"E{evidence_id:03d}"

    evidence_registry[evidence_key] = {

        "type": "dataset_statistic",

        "dataset": dataset,

        "predicted_anomalies": int(anomaly_count),

        "occurrences": int(
            dataset_occurrences[dataset]
        ),

        "maximum_peak_value": dataset_metrics[
            dataset
        ]["maximum_peak_value"],

        "highest_anomaly_score": dataset_metrics[
            dataset
        ]["highest_anomaly_score"]

    }

    evidence_id += 1


# Preserve original incident records as source evidence.

for index, incident in enumerate(
    incident_context,
    start=1
):

    evidence_registry[f"INC{index:03d}"] = {

        "type": "incident_record",

        "incident_data": incident

    }


print("\n========== VERIFIED EVIDENCE REGISTRY ==========")

print(
    json.dumps(
        evidence_registry,
        indent=4,
        default=str
    )
)


# ============================================================
# STEP 5: CREATE THE STRUCTURED AI PROMPT
# ============================================================

prompt = f"""
You are a Cloud Observability Incident Analyst.

Your task is to analyze the supplied verified evidence.

VERIFIED STATISTICS:

{json.dumps(verified_statistics, indent=2)}

VERIFIED EVIDENCE REGISTRY:

{json.dumps(evidence_registry, indent=2, default=str)}


Generate a JSON object containing a list named "claims".

Each claim must contain these fields:

1. claim:
   A concise factual statement or hypothesis.

2. claim_type:
   Must be either "verified_fact" or "hypothesis".

3. evidence_ids:
   A list containing evidence IDs from the supplied registry.

4. dataset:
   Dataset name for dataset-level claims.
   Use null for overall statistics or hypotheses without a dataset.

5. metric:
   Must be one of these values:

   - predicted_anomalies
   - occurrences
   - maximum_peak_value
   - highest_anomaly_score
   - total_predicted_anomalies

   Use null for hypotheses without a numerical metric.

6. reported_value:
   Exact numerical value for a verified numerical claim.
   Use null for hypotheses.


IMPORTANT RULES:

1. Use only evidence IDs present in the registry.

2. Every verified numerical claim must reference exactly
   one evidence ID that directly supports its metric and value.

3. Use the exact values supplied in the evidence registry.

4. Do not invent numerical values.

5. Include claims covering all four datasets present in
   the evidence registry.

6. Generate exactly 6 claims:
   - One overall anomaly-count claim.
   - One anomaly-count claim for each of the four datasets.
   - One additional dataset-level metric claim.

7. Keep every claim concise.
8. Do not generate multiple hypotheses.

9. Possible explanations must be labelled as hypotheses.

10. Hypotheses must not be described as verified facts.

11. Do not use evidence IDs that do not exist.

12. Return valid JSON only. Do not use Markdown code fences.


EXPECTED JSON FORMAT:

{{
    "claims": [
        {{
            "claim": "Data ingress recorded 320 predicted anomalies.",
            "claim_type": "verified_fact",
            "evidence_ids": ["E002"],
            "dataset": "data-ingress-rate",
            "metric": "predicted_anomalies",
            "reported_value": 320
        }},
        {{
            "claim": "The unusual activity may be associated with a change in traffic.",
            "claim_type": "hypothesis",
            "evidence_ids": ["INC001"],
            "dataset": "data-ingress-rate",
            "metric": null,
            "reported_value": null
        }}
    ]
}}
"""



# STEP 6: DEFINE JSON SCHEMA

claim_schema = {
    "type": "object",
    "properties": {
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "claim": {"type": "string"},
                    "claim_type": {
                        "type": "string",
                        "enum": ["verified_fact", "hypothesis"]
                    },
                    "evidence_ids": {
                        "type": "array",
                        "items": {"type": "string"}
                    },
                    "dataset": {
                        "type": ["string", "null"]
                    },
                    "metric": {
                        "type": ["string", "null"],
                        "enum": [
                            "predicted_anomalies",
                            "occurrences",
                            "maximum_peak_value",
                            "highest_anomaly_score",
                            "total_predicted_anomalies",
                            None
                        ]
                    },
                    "reported_value": {
                        "type": ["number", "null"]
                    }
                },
                "required": [
                    "claim",
                    "claim_type",
                    "evidence_ids",
                    "dataset",
                    "metric",
                    "reported_value"
                ],
                "additionalProperties": False
            }
        }
    },
    "required": ["claims"],
    "additionalProperties": False
}


# STEP 7: SEND PROMPT TO GEMMA

response = ollama.chat(
    model="gemma4:e2b",
    messages=[
        {
            "role": "user",
            "content": prompt
        }
    ],
    format=claim_schema,
    options={
        "num_ctx": 8192,
        "num_predict": 3000,
        "temperature": 0
    }
)
print("\n========== GEMMA GENERATION DIAGNOSTICS ==========")

print("Finish reason:", response.get("done_reason"))

print("Prompt tokens:", response.get("prompt_eval_count"))

print("Generated tokens:", response.get("eval_count"))

print("Generated response length:",
      len(response["message"]["content"]))

if response.get("done_reason") == "length":

    print("\nWARNING: Gemma reached its generation limit.")

    print("Generated tokens:", response.get("eval_count"))

    print("Increase num_predict and run again.")

    raise SystemExit(1)



# ============================================================
# STEP 7: PARSE GEMMA'S JSON RESPONSE
# ============================================================

raw_response = response["message"]["content"].strip()

try:

    # First, attempt to parse the response directly.

    try:

        ai_output = json.loads(raw_response)

    except json.JSONDecodeError:

        # If Gemma includes Markdown fences or extra text,
        # try extracting the JSON object.

        cleaned_response = re.sub(
            r"^```(?:json)?\s*|\s*```$",
            "",
            raw_response,
            flags=re.IGNORECASE
        ).strip()

        try:

            ai_output = json.loads(cleaned_response)

        except json.JSONDecodeError:

            json_match = re.search(
                r"\{.*\}",
                cleaned_response,
                re.DOTALL
            )

            if not json_match:
                raise

            ai_output = json.loads(
                json_match.group(0)
            )


    if not isinstance(ai_output, dict):
        raise ValueError(
            "Gemma response must be a JSON object."
        )

    claims = ai_output.get("claims")

    if not isinstance(claims, list):
        raise ValueError(
            "'claims' must be a list."
        )

    if not claims:
        raise ValueError(
            "Gemma returned an empty claims list."
        )

    print("\nGEMMA JSON PARSING SUCCESSFUL")

    print("\n========== GENERATED STRUCTURED CLAIMS ==========")

    print(
        json.dumps(
            claims,
            indent=4
        )
    )


except (json.JSONDecodeError, KeyError, ValueError) as error:

    print("\nGEMMA JSON PARSING FAILED")

    print("Reason:", error)

    print("\nRaw Gemma response:")

    print(raw_response)

    raise SystemExit(1)


# ============================================================
# STEP 8: DETERMINISTIC EVIDENCE VALIDATION
# ============================================================

def numbers_match(reported_value, expected_value, metric):

    """
    Compare model-reported numerical values against
    values in the verified evidence registry.
    """

    if reported_value is None:
        return False

    try:

        reported = float(reported_value)

        expected = float(expected_value)

    except (TypeError, ValueError):

        return False

    if not math.isfinite(reported):
        return False

    if not math.isfinite(expected):
        return False

    # Count metrics should match exactly.

    if metric in (
        "predicted_anomalies",
        "occurrences",
        "total_predicted_anomalies"
    ):

        return reported == expected

    # Floating-point metrics use a small tolerance.

    return math.isclose(
        reported,
        expected,
        rel_tol=1e-6,
        abs_tol=0.0001
    )


def validate_structured_claims(claims, evidence_registry):

    """
    Validate Gemma's structured claims.

    VERIFIED means the numerical fields match the referenced
    evidence. It does not prove every word in the natural-language
    claim is semantically correct.

    Hypotheses always require human review.
    """

    results = []

    allowed_metrics = {

        "predicted_anomalies",

        "occurrences",

        "maximum_peak_value",

        "highest_anomaly_score",

        "total_predicted_anomalies"

    }

    for index, claim in enumerate(claims, start=1):

        claim_errors = []

        status = "REJECTED"

        if not isinstance(claim, dict):

            results.append({

                "claim_number": index,

                "claim": str(claim),

                "status": "REJECTED",

                "errors": [
                    "Claim must be a JSON object."
                ]

            })

            continue


        claim_text = claim.get("claim")

        claim_type = claim.get("claim_type")

        evidence_ids = claim.get("evidence_ids")

        dataset = claim.get("dataset")

        metric = claim.get("metric")

        reported_value = claim.get("reported_value")


        # ----------------------------------------------------
        # 1. Validate required fields
        # ----------------------------------------------------

        if not isinstance(claim_text, str) or not claim_text.strip():

            claim_errors.append(
                "Claim text is missing or invalid."
            )

        if claim_type not in (
            "verified_fact",
            "hypothesis"
        ):

            claim_errors.append(
                "Invalid claim_type."
            )

        if not isinstance(evidence_ids, list):

            claim_errors.append(
                "evidence_ids must be a list."
            )

            evidence_ids = []


        # ----------------------------------------------------
        # 2. Validate evidence IDs
        # ----------------------------------------------------

        if not evidence_ids:

            claim_errors.append(
                "No evidence IDs provided."
            )

        for evidence_id in evidence_ids:

            if evidence_id not in evidence_registry:

                claim_errors.append(
                    f"Unknown evidence ID: {evidence_id}"
                )


        # ----------------------------------------------------
        # 3. Validate verified numerical facts
        # ----------------------------------------------------

        if claim_type == "verified_fact":

            if len(evidence_ids) != 1:

                claim_errors.append(
                    "A verified numerical claim must reference "
                    "exactly one evidence ID."
                )

            elif evidence_ids[0] in evidence_registry:

                evidence = evidence_registry[
                    evidence_ids[0]
                ]

                if metric not in allowed_metrics:

                    claim_errors.append(
                        f"Unsupported metric: {metric}"
                    )

                elif evidence["type"] == "overall_statistic":

                    if metric != "total_predicted_anomalies":

                        claim_errors.append(
                            "Metric does not match overall evidence."
                        )

                    elif dataset is not None:

                        claim_errors.append(
                            "Overall statistic must have dataset=null."
                        )

                    elif not numbers_match(
                        reported_value,
                        evidence["value"],
                        metric
                    ):

                        claim_errors.append(
                            f"Incorrect value: reported "
                            f"{reported_value}, expected "
                            f"{evidence['value']}."
                        )


                elif evidence["type"] == "dataset_statistic":

                    if dataset != evidence["dataset"]:

                        claim_errors.append(
                            "Dataset does not match referenced evidence."
                        )

                    elif metric not in evidence:

                        claim_errors.append(
                            f"Metric {metric} is unavailable "
                            "in the referenced evidence."
                        )

                    elif not numbers_match(
                        reported_value,
                        evidence[metric],
                        metric
                    ):

                        claim_errors.append(
                            f"Incorrect {metric}: reported "
                            f"{reported_value}, expected "
                            f"{evidence[metric]}."
                        )

                else:

                    claim_errors.append(
                        "Evidence type is not valid for a "
                        "verified numerical claim."
                    )


        # ----------------------------------------------------
        # 4. Validate hypotheses
        # ----------------------------------------------------

        if claim_type == "hypothesis":

            # A hypothesis is not a verified fact.
            # Valid evidence references do not prove a hypothesis.

            if metric is not None:

                claim_errors.append(
                    "Hypotheses must use metric=null."
                )

            if reported_value is not None:

                claim_errors.append(
                    "Hypotheses must use reported_value=null."
                )

            if not claim_errors:

                status = "HYPOTHESIS_REQUIRES_REVIEW"


        # ----------------------------------------------------
        # 5. Determine final validation status
        # ----------------------------------------------------

        if claim_errors:

            status = "REJECTED"

        elif claim_type == "verified_fact":

            status = "NUMERICALLY_VERIFIED"


        results.append({

            "claim_number": index,

            "claim": claim_text,

            "claim_type": claim_type,

            "evidence_ids": evidence_ids,

            "dataset": dataset,

            "metric": metric,

            "reported_value": reported_value,

            "status": status,

            "errors": claim_errors

        })


    return results


# ============================================================
# STEP 9: VALIDATE GEMMA'S ACTUAL CLAIMS
# ============================================================

claim_validation_results = validate_structured_claims(

    claims,

    evidence_registry

)


print("\n========== GEMMA CLAIM VALIDATION ==========")

print(
    json.dumps(
        claim_validation_results,
        indent=4,
        default=str
    )
)


# ============================================================
# STEP 10: GENERATE VALIDATION SUMMARY
# ============================================================

verified_count = sum(

    result["status"] == "NUMERICALLY_VERIFIED"

    for result in claim_validation_results

)

hypothesis_count = sum(

    result["status"] == "HYPOTHESIS_REQUIRES_REVIEW"

    for result in claim_validation_results

)

rejected_count = sum(

    result["status"] == "REJECTED"

    for result in claim_validation_results

)


print("\n========== VALIDATION SUMMARY ==========")

print("Total claims:", len(claim_validation_results))

print("Numerically verified claims:", verified_count)

print("Hypotheses requiring review:", hypothesis_count)

print("Rejected claims:", rejected_count)


# ============================================================
# STEP 11: CHECK DATASET COVERAGE
# ============================================================

expected_datasets = set(
    dataset_anomaly_totals.keys()
)

covered_datasets = {

    result["dataset"]

    for result in claim_validation_results

    if result["dataset"] is not None

    and result["status"] != "REJECTED"

}

missing_datasets = expected_datasets - covered_datasets


print("\n========== DATASET COVERAGE ==========")

print("Datasets in evidence:", sorted(expected_datasets))

print("Datasets covered by claims:", sorted(covered_datasets))

if missing_datasets:

    print("Missing dataset coverage:", sorted(missing_datasets))

else:

    print("All datasets are covered by the generated claims.")


# ============================================================
# STEP 12: DISPLAY FINAL AI INCIDENT INTELLIGENCE OUTPUT
# ============================================================

print("\n========== AI INCIDENT INTELLIGENCE OUTPUT ==========")

for result in claim_validation_results:

    print("\nClaim:", result["claim"])

    print("Type:", result.get("claim_type"))

    print("Evidence:", result["evidence_ids"])

    print("Validation status:", result["status"])

    if result["errors"]:

        print("Validation errors:")

        for error in result["errors"]:

            print("-", error)


print("\n========== ANALYSIS COMPLETED ==========")

# ============================================================
# STEP 13: AI-POWERED INCIDENT INTERPRETATION
# ============================================================

print("\n========== AI INCIDENT INTERPRETATION ==========")

# Select the highest-anomaly incident record.
selected_incident = incident_context[0]

# Prepare the evidence for Gemma.
incident_evidence = {

    "incident_hour": str(
        selected_incident["incident_hour"]
    ),

    "affected_datasets": selected_incident[
        "affected_datasets"
    ],

    "total_predicted_anomalies": int(
        selected_incident["total_predicted_anomalies"]
    ),

    "service_details": selected_incident[
        "service_details"
    ]

}

# Construct the incident interpretation prompt.
incident_prompt = f"""
You are a Cloud Observability Incident Analyst.

Analyze the following incident evidence.

INCIDENT EVIDENCE:

{json.dumps(incident_evidence, indent=4, default=str)}

Your task is to explain the unusual telemetry behaviour
to a cloud operations engineer.

Follow this structure:

1. INCIDENT OVERVIEW
   Briefly explain when the incident occurred and
   which datasets showed anomalies.

2. OBSERVED BEHAVIOUR
   Describe only the patterns directly supported
   by the supplied evidence.

3. POSSIBLE EXPLANATIONS
   Suggest reasonable investigation hypotheses.
   Clearly label them as unconfirmed.
   Do not invent a root cause.

4. RECOMMENDED INVESTIGATION
   Suggest what an engineer should inspect next,
   such as application logs, request traces,
   traffic metrics, database metrics or infrastructure
   resource utilization.

IMPORTANT RULES:

- Use only the supplied incident evidence for observations.
- Do not invent metrics or numerical values.
- Do not claim that one dataset caused another dataset's
  anomalies.
- Do not claim that a database crashed or was overloaded.
- Clearly distinguish observations from hypotheses.
- Explain what additional evidence is needed to
  establish a root cause.
- Keep the explanation concise and technically clear.
"""

# Send the incident evidence to Gemma.
interpretation_response = ollama.chat(

    model="gemma4:e2b",

    messages=[
        {
            "role": "user",
            "content": incident_prompt
        }
    ],

    options={
        "num_ctx": 8192,
        "num_predict": 1000,
        "temperature": 0.2
    }

)

incident_explanation = interpretation_response[
    "message"
]["content"]

# Display the generated explanation.
print("\nINCIDENT TIME:")
print(incident_evidence["incident_hour"])

print("\nGEMMA INCIDENT EXPLANATION:\n")
print(incident_explanation)

print("\n========== INCIDENT INTERPRETATION COMPLETED ==========")
