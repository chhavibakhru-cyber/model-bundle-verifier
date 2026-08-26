from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
import hashlib
import json
import math
import re

app = FastAPI()


REQUIRED_FILES = [
    "README.md",
    "training_manifest.json",
    "evaluation.json",
    "inventory.json",
    "adapter_model.safetensors",
    "adapter_config.json",
]

UNSAFE_EXTENSIONS = (".bin", ".pt", ".pth", ".pkl", ".pickle")

HEX40 = re.compile(r"^[0-9a-f]{40}$")


def violation_sort_key(code):
    return code.encode("utf-8")


def clean_violations(violations):
    return sorted(set(violations), key=violation_sort_key)


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def compact_json(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")


def is_finite_01(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and 0 <= value <= 1
    )


def parse_json_file(files, name, violations):
    if name not in files:
        violations.append(f"MISSING_FILE:{name}")
        return None

    try:
        return json.loads(files[name])
    except Exception:
        violations.append(f"INVALID_JSON:{name}")
        return None


def validate_policy(policy, violations):
    if not isinstance(policy, dict):
        violations.append("INVALID_POLICY")
        return None

    required_slices = policy.get("requiredSlices")

    valid = True

    if (
        not isinstance(required_slices, list)
        or not required_slices
        or any(
            not isinstance(x, str) or not x
            for x in required_slices
        )
        or len(set(required_slices)) != len(required_slices)
    ):
        valid = False

    for field in ("license", "intendedUse", "limitations"):
        if not isinstance(policy.get(field), str) or not policy[field]:
            valid = False

    if not valid:
        violations.append("INVALID_POLICY")
        return None

    return policy


def validate_inventory(files, inventory, violations):
    if not isinstance(inventory, list):
        violations.append("INVALID_JSON:inventory.json")
        return None

    expected_names = sorted(
        [name for name in files if name != "inventory.json"],
        key=lambda x: x.encode("utf-8"),
    )

    recomputed = []

    for name in expected_names:
        raw = files[name]
        raw_bytes = raw.encode("utf-8")

        recomputed.append(
            {
                "name": name,
                "bytes": len(raw_bytes),
                "sha256": sha256_bytes(raw_bytes),
            }
        )

    valid = True

    if len(inventory) != len(recomputed):
        valid = False
    else:
        for actual, expected in zip(inventory, recomputed):
            if (
                not isinstance(actual, dict)
                or list(actual.keys()) != ["name", "bytes", "sha256"]
                or actual != expected
            ):
                valid = False
                break

    if not valid:
        violations.append("INVENTORY_MISMATCH")

    inventory_digest = sha256_bytes(compact_json(recomputed))

    return inventory_digest


def validate_adapter_config(config, violations):
    if not isinstance(config, dict):
        violations.append("INVALID_ADAPTER_CONFIG")
        return

    r = config.get("r")
    targets = config.get("target_modules")

    valid_r = (
        isinstance(r, int)
        and not isinstance(r, bool)
        and r > 0
        and r <= 9007199254740991
    )

    valid_targets = (
        isinstance(targets, list)
        and len(targets) > 0
        and all(isinstance(x, str) and x for x in targets)
        and len(set(targets)) == len(targets)
    )

    if not valid_r or not valid_targets:
        violations.append("INVALID_ADAPTER_CONFIG")


def validate_training_manifest(manifest, violations):
    if not isinstance(manifest, dict):
        violations.append("INVALID_TRAINING_MANIFEST")
        return

    base = manifest.get("baseRevision")

    if not isinstance(base, str):
        violations.append("INVALID_TRAINING_MANIFEST")
    elif not HEX40.fullmatch(base):
        violations.append("MUTABLE_BASE_REVISION")

    fields = [
        "task",
        "datasetDigest",
        "codeDigest",
        "trainingConfigDigest",
        "modelArtifactDigest",
        "evaluationArtifactDigest",
    ]

    for field in fields:
        if field not in manifest:
            violations.append(f"MISSING_MANIFEST_FIELD:{field}")
        elif not isinstance(manifest[field], str) or not manifest[field]:
            violations.append(f"MISSING_MANIFEST_FIELD:{field}")


def extract_model_card(readme):
    marker = '<!-- tds-model-card '
    positions = []

    start = 0
    while True:
        pos = readme.find(marker, start)
        if pos == -1:
            break
        positions.append(pos)
        start = pos + len(marker)

    if len(positions) == 0:
        return "missing", None

    if len(positions) > 1:
        return "count", None

    start = positions[0] + len(marker)
    end = readme.find("-->", start)

    if end == -1:
        return "invalid", None

    payload = readme[start:end]

    try:
        value = json.loads(payload)
    except Exception:
        return "invalid", None

    if not isinstance(value, dict):
        return "invalid", None

    return "ok", value


def validate_model_card(readme, manifest, policy, violations):
    status, card = extract_model_card(readme)

    if status == "missing":
        violations.append("MISSING_MODEL_CARD")
        return

    if status == "count":
        violations.append("MODEL_CARD_COUNT")
        return

    if status == "invalid":
        violations.append("INVALID_MODEL_CARD")
        return

    required_matches = {
        "task": manifest.get("task"),
        "baseRevision": manifest.get("baseRevision"),
        "datasetDigest": manifest.get("datasetDigest"),
        "modelArtifactDigest": manifest.get("modelArtifactDigest"),
        "license": policy.get("license"),
        "intendedUse": policy.get("intendedUse"),
        "limitations": policy.get("limitations"),
    }

    for field, expected in required_matches.items():
        if card.get(field) != expected:
            violations.append("MODEL_CARD_MISMATCH")
            return


@app.post("/verify-bundle")
async def verify_bundle(request: Request):
    try:
        body = await request.json()
    except Exception:
        return JSONResponse(
            status_code=400,
            content={"error": "INVALID_INPUT"},
        )

    if not isinstance(body, dict):
        return JSONResponse(
            status_code=400,
            content={"error": "INVALID_INPUT"},
        )

    policy = body.get("policy")
    files = body.get("files")

    if not isinstance(policy, dict) or not isinstance(files, dict):
        return JSONResponse(
            status_code=400,
            content={"error": "INVALID_INPUT"},
        )

    # Files must map names to UTF-8 strings.
    for name, value in files.items():
        if not isinstance(name, str) or not isinstance(value, str):
            return JSONResponse(
                status_code=400,
                content={"error": "INVALID_INPUT"},
            )

    violations = []

    policy = validate_policy(policy, violations)

    # Required files.
    for name in REQUIRED_FILES:
        if name not in files:
            violations.append(f"MISSING_FILE:{name}")

    # Unsafe weight extensions and untracked/extra files.
    for name in files:
        if name.lower().endswith(UNSAFE_EXTENSIONS):
            violations.append("UNSAFE_WEIGHTS")

        if name not in REQUIRED_FILES:
            violations.append("UNTRACKED_FILE")

    inventory_digest = ""

    # Inventory.
    if "inventory.json" in files:
        try:
            inventory = json.loads(files["inventory.json"])
        except Exception:
            inventory = None
            violations.append("INVALID_JSON:inventory.json")

        if inventory is not None:
            digest = validate_inventory(
                files,
                inventory,
                violations,
            )
            if digest is not None:
                inventory_digest = digest

    # Adapter config.
    if "adapter_config.json" in files:
        try:
            config = json.loads(files["adapter_config.json"])
        except Exception:
            config = None
            violations.append("INVALID_JSON:adapter_config.json")

        if config is not None:
            validate_adapter_config(config, violations)

    # Training manifest.
    manifest = None

    if "training_manifest.json" in files:
        try:
            manifest = json.loads(files["training_manifest.json"])
        except Exception:
            violations.append("INVALID_JSON:training_manifest.json")

        if manifest is not None:
            validate_training_manifest(
                manifest,
                violations,
            )

    # Artifact digests.
    model_digest = None
    evaluation_digest = None

    if "adapter_model.safetensors" in files:
        model_digest = sha256_bytes(
            files["adapter_model.safetensors"].encode("utf-8")
        )

    if "evaluation.json" in files:
        evaluation_digest = sha256_bytes(
            files["evaluation.json"].encode("utf-8")
        )

    if isinstance(manifest, dict):
        expected_model = manifest.get("modelArtifactDigest")
        expected_eval = manifest.get("evaluationArtifactDigest")

        if (
            isinstance(expected_model, str)
            and model_digest is not None
            and expected_model != model_digest
        ):
            violations.append("MODEL_ARTIFACT_MISMATCH")

        if (
            isinstance(expected_eval, str)
            and evaluation_digest is not None
            and expected_eval != evaluation_digest
        ):
            violations.append("EVALUATION_ARTIFACT_MISMATCH")

    # Evaluation.
    evaluation = None

    if "evaluation.json" in files:
        try:
            evaluation = json.loads(files["evaluation.json"])
        except Exception:
            evaluation = None
            violations.append("INVALID_JSON:evaluation.json")

    if evaluation is not None:
        if not isinstance(evaluation, dict):
            violations.append("INVALID_EVALUATION")
        else:
            evaluation_model_digest = evaluation.get(
                "modelArtifactDigest"
            )

            if (
                model_digest is not None
                and evaluation_model_digest != model_digest
            ):
                violations.append("EVALUATION_DIGEST_MISMATCH")

            aggregate = evaluation.get("aggregate")

            if not is_finite_01(aggregate):
                violations.append("INVALID_AGGREGATE")

            slices = evaluation.get("slices")

            if not isinstance(slices, dict):
                slices = {}

            if policy is not None:
                for required_slice in policy["requiredSlices"]:
                    if required_slice not in slices:
                        violations.append(
                            f"MISSING_SLICE:{required_slice}"
                        )
                    elif not is_finite_01(
                        slices[required_slice]
                    ):
                        violations.append(
                            f"SLICE_RANGE:{required_slice}"
                        )

    # Model card.
    if "README.md" in files and manifest is not None and policy is not None:
        validate_model_card(
            files["README.md"],
            manifest,
            policy,
            violations,
        )
    elif "README.md" in files:
        # Still perform model-card validation when manifest/policy
        # have structural problems.
        if policy is not None:
            dummy_manifest = manifest if isinstance(manifest, dict) else {}
            validate_model_card(
                files["README.md"],
                dummy_manifest,
                policy,
                violations,
            )

    violations = clean_violations(violations)

    return {
        "decision": "admit" if not violations else "reject",
        "violations": violations,
        "inventoryDigest": inventory_digest,
    }
