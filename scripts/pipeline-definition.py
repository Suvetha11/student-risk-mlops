"""Emit the SageMaker Pipelines definition for one student-risk release.

Adapted from the workshop's scripts/pipeline-definition.py (MIT; see THIRD_PARTY_NOTICES.md).
Kept: the native JSON definition, the TrainModel and EvaluateModel steps, network isolation,
the PropertyFile + JsonGet condition, RegisterModel as PendingManualApproval and the Fail step.
Changed for this project:
  * NEW PrepareData step: builds the day-70 features from the five raw OULAD files.
  * The gate checks three metrics, and their defaults come from config/release_criteria.yaml.
  * NEW ModelType parameter, so a deliberately weak model (dummy) can be run to show the gate rejecting it.
  * NEW training mode. "processing" (default) runs train.py as a Processing job, for accounts whose
    SageMaker training-job quota is 0 (new accounts often are); train.py then writes model.tar.gz
    itself. "training" uses a SageMaker Training job, as in the workshop. Both use the same image and
    produce the same model.tar.gz, so evaluation, the gate, the registry and deployment are unchanged.

Usage (called by scripts/deploy.sh):
  python scripts/pipeline-definition.py BUCKET RAW_DATA_URI TRAINING_IMAGE SERVING_IMAGE JOB_ROLE \
      PACKAGE_GROUP VERSION TRAINING_TYPE PROCESSING_TYPE SERVING_TYPE CRITERIA_YAML [TRAINING_MODE]
"""
import json
import sys

import yaml

# Gate metric -> pipeline parameter name. Each one must be in config/release_criteria.yaml.
TRAINING_MODES = ("processing", "training")

GATE = {
    "at_risk_recall": "MinAtRiskRecall",
    "macro_f1": "MinMacroF1",
    "roc_auc": "MinRocAuc",
}


def load_minimums(path):
    with open(path) as fh:
        criteria = yaml.safe_load(fh)["criteria"]
    missing = [m for m in GATE if m not in criteria or "min" not in criteria[m]]
    if missing:
        raise SystemExit(f"{path} has no minimum for: {', '.join(missing)}")
    return {m: float(criteria[m]["min"]) for m in GATE}


def build(bucket, raw_uri, training_image, serving_image, job_role, package_group, version,
          training_type, processing_type, serving_type, minimums, training_mode="processing"):
    if training_mode not in TRAINING_MODES:
        raise SystemExit(f"training mode must be one of {TRAINING_MODES}")
    execution_id = {"Get": "Execution.PipelineExecutionId"}

    def s3_under(prefix, *rest):
        return {"Std:Join": {"On": "/", "Values": [f"s3://{bucket}/{prefix}", execution_id, *rest]}}

    def processing_input(name, uri):
        return {
            "InputName": name,
            "S3Input": {
                "S3Uri": uri,
                "LocalPath": f"/opt/ml/processing/{name}",
                "S3DataType": "S3Prefix",
                "S3InputMode": "File",
                "S3DataDistributionType": "FullyReplicated",
            },
        }

    def processing_output(name, local_path, uri):
        return {
            "OutputName": name,
            "S3Output": {"S3Uri": uri, "LocalPath": local_path, "S3UploadMode": "EndOfJob"},
        }

    def prepared(name):
        return {"Get": f"Steps.PrepareData.ProcessingOutputConfig.Outputs['{name}'].S3Output.S3Uri"}

    report_uri = s3_under("evaluation-output", "evaluation.json")
    train_env = {"MODEL_VERSION": version, "MODEL_TYPE": {"Get": "Parameters.ModelType"}}

    # NEW: PrepareData turns the raw OULAD files into train.csv and test.csv (split by student).
    prepare = {
        "Name": "PrepareData",
        "Type": "Processing",
        "Arguments": {
            "RoleArn": job_role,
            "AppSpecification": {
                "ImageUri": training_image,
                "ContainerEntrypoint": ["python", "/opt/program/prepare.py"],
                "ContainerArguments": [
                    "--raw-dir", "/opt/ml/processing/input",
                    "--out-dir", "/opt/ml/processing/output",
                ],
            },
            "ProcessingInputs": [processing_input("input", raw_uri)],
            "ProcessingResources": {
                "ClusterConfig": {"InstanceCount": 1, "InstanceType": processing_type, "VolumeSizeInGB": 10}
            },
            "ProcessingOutputConfig": {"Outputs": [
                processing_output("train", "/opt/ml/processing/output/train", s3_under("processed-data", "train")),
                processing_output("test", "/opt/ml/processing/output/test", s3_under("processed-data", "test")),
                processing_output("summary", "/opt/ml/processing/output/summary", s3_under("processed-data", "summary")),
            ]},
            "NetworkConfig": {"EnableNetworkIsolation": True},
            "StoppingCondition": {"MaxRuntimeInSeconds": 1800},
        },
    }

    if training_mode == "training":
        # Workshop design: a SageMaker Training job; SageMaker packs /opt/ml/model into model.tar.gz.
        model_uri = {"Get": "Steps.TrainModel.ModelArtifacts.S3ModelArtifacts"}
        model_prefix = model_uri
        training = {
            "Name": "TrainModel",
            "Type": "Training",
            "Arguments": {
                "RoleArn": job_role,
                "AlgorithmSpecification": {"TrainingImage": training_image, "TrainingInputMode": "File"},
                "InputDataConfig": [{
                    "ChannelName": "train",
                    "DataSource": {"S3DataSource": {
                        "S3DataType": "S3Prefix",
                        "S3Uri": prepared("train"),
                        "S3DataDistributionType": "FullyReplicated",
                    }},
                }],
                "OutputDataConfig": {"S3OutputPath": f"s3://{bucket}/training-output"},
                "ResourceConfig": {"InstanceType": training_type, "InstanceCount": 1, "VolumeSizeInGB": 10},
                "StoppingCondition": {"MaxRuntimeInSeconds": 1800},
                "Environment": train_env,
                "EnableNetworkIsolation": True,
            },
        }
    else:
        # NEW: the same train.py as a Processing job; it writes model.tar.gz to the output folder.
        model_prefix = {"Get": "Steps.TrainModel.ProcessingOutputConfig.Outputs['model'].S3Output.S3Uri"}
        model_uri = {"Std:Join": {"On": "/", "Values": [model_prefix, "model.tar.gz"]}}
        training = {
            "Name": "TrainModel",
            "Type": "Processing",
            "Arguments": {
                "RoleArn": job_role,
                "AppSpecification": {
                    "ImageUri": training_image,
                    "ContainerEntrypoint": ["python", "/opt/program/train.py"],
                    "ContainerArguments": [
                        "--train-dir", "/opt/ml/processing/train",
                        "--model-dir", "/opt/ml/processing/work",
                        "--archive", "/opt/ml/processing/model/model.tar.gz",
                    ],
                },
                "Environment": train_env,
                "ProcessingInputs": [processing_input("train", prepared("train"))],
                "ProcessingResources": {
                    "ClusterConfig": {"InstanceCount": 1, "InstanceType": training_type, "VolumeSizeInGB": 10}
                },
                "ProcessingOutputConfig": {"Outputs": [
                    processing_output("model", "/opt/ml/processing/model", s3_under("training-output")),
                ]},
                "NetworkConfig": {"EnableNetworkIsolation": True},
                "StoppingCondition": {"MaxRuntimeInSeconds": 1800},
            },
        }

    evaluation = {
        "Name": "EvaluateModel",
        "Type": "Processing",
        "PropertyFiles": [{
            "PropertyFileName": "EvaluationReport",
            "OutputName": "evaluation",
            "FilePath": "evaluation.json",
        }],
        "Arguments": {
            "RoleArn": job_role,
            "AppSpecification": {
                "ImageUri": training_image,
                "ContainerEntrypoint": ["python", "/opt/program/evaluate.py"],
                "ContainerArguments": [
                    "--model-dir", "/opt/ml/processing/model",
                    "--test-dir", "/opt/ml/processing/test",
                    "--out-dir", "/opt/ml/processing/evaluation",
                ],
            },
            "ProcessingInputs": [processing_input("model", model_prefix), processing_input("test", prepared("test"))],
            "ProcessingResources": {
                "ClusterConfig": {"InstanceCount": 1, "InstanceType": processing_type, "VolumeSizeInGB": 10}
            },
            "ProcessingOutputConfig": {"Outputs": [
                processing_output("evaluation", "/opt/ml/processing/evaluation", s3_under("evaluation-output")),
            ]},
            "NetworkConfig": {"EnableNetworkIsolation": True},
            "StoppingCondition": {"MaxRuntimeInSeconds": 900},
        },
    }

    register = {
        "Name": "RegisterCandidate",
        "Type": "RegisterModel",
        "Arguments": {
            "ModelPackageGroupName": package_group,
            "ModelPackageDescription": f"Student-risk release {version}",
            "ModelApprovalStatus": "PendingManualApproval",
            "SkipModelValidation": "All",
            "CustomerMetadataProperties": {"ReleaseVersion": version},
            "InferenceSpecification": {
                "Containers": [{"Image": serving_image, "ModelDataUrl": model_uri}],
                "SupportedContentTypes": ["application/json"],
                "SupportedResponseMIMETypes": ["application/json"],
                "SupportedRealtimeInferenceInstanceTypes": [serving_type],
            },
            "ModelMetrics": {"ModelQuality": {
                "Statistics": {"ContentType": "application/json", "S3Uri": report_uri},
            }},
        },
    }

    # CHANGED: three conditions; all must hold. Left: the metric from evaluation.json.
    # Right: a pipeline parameter whose default comes from config/release_criteria.yaml.
    conditions = [{
        "Type": "GreaterThanOrEqualTo",
        "LeftValue": {"Std:JsonGet": {
            "PropertyFile": {"Get": "Steps.EvaluateModel.PropertyFiles.EvaluationReport"},
            "Path": f"metrics.{metric}.value",
        }},
        "RightValue": {"Get": f"Parameters.{parameter}"},
    } for metric, parameter in GATE.items()]

    gate = {
        "Name": "CheckReleaseCriteria",
        "Type": "Condition",
        "Arguments": {
            "Conditions": conditions,
            "IfSteps": [register],
            "ElseSteps": [{
                "Name": "RejectBelowThreshold",
                "Type": "Fail",
                "Arguments": {"ErrorMessage": (
                    "Candidate rejected: at-risk recall, macro-F1 or ROC AUC is below the release "
                    "criteria in config/release_criteria.yaml. See evaluation.json for this run.")},
            }],
        },
    }

    parameters = [{
        "Name": "ModelType",
        "Type": "String",
        "DefaultValue": "lightgbm",
        "Description": "lightgbm (the release candidate), logreg, or dummy (guesses; must be rejected).",
    }] + [{
        "Name": parameter,
        "Type": "Float",
        "DefaultValue": minimums[metric],
        "Description": f"Minimum {metric} from config/release_criteria.yaml.",
    } for metric, parameter in GATE.items()]

    return {
        "Version": "2020-12-01",
        "Parameters": parameters,
        "Steps": [prepare, training, evaluation, gate],
    }


def main(argv):
    if len(argv) not in (11, 12):
        raise SystemExit(__doc__)
    args, criteria_path = argv[:10], argv[10]
    mode = argv[11] if len(argv) == 12 else "processing"
    print(json.dumps(build(*args, minimums=load_minimums(criteria_path), training_mode=mode), indent=2))


if __name__ == "__main__":
    main(sys.argv[1:])
