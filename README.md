# Subscriber complaint triage for a magazine

A complaint is masked, classified by a custom model on Amazon SageMaker AI, summarised by a Groq-hosted model
(or a model on Amazon Bedrock, where the account has quota), validated, and placed in a team queue or a human review queue.

## Architecture

```mermaid
flowchart LR
  subgraph Release
    D[Synthetic CSV] --> T[SageMaker Pipeline: train, evaluate]
    T --> G{gate.json}
    G -->|fail| X[Stop]
    G -->|pass| R[Model Registry: manual approval]
    R --> C[GitHub Actions deploy, OIDC]
    C --> E[SageMaker endpoint]
  end
  S[Complaint] --> M[Local masking] --> A[Bedrock ApplyGuardrail]
  A -->|masked text, IAM call| E
  E --> F[Groq summary, output checked by the guardrail]
  F --> V{Validate}
  V -->|ok| Q[Team queue]
  V -->|doubt or failure| H[Human review]
  A -->|blocked or unavailable| H
```

## Test locally (no AWS needed)

```bash
uv venv --python 3.13 && source .venv/bin/activate
uv pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The tests include a deliberately broken model (shuffled labels) that the release gate rejects.

## Build, approve and deploy the model

Training runs in a Processing job, because the account had no Training job quota. Where the workshop
docs mention a training job, look at the `TrainModel` processing job. The region used is `ap-south-1`.

Set `AWS_PROFILE`, `AWS_REGION` and `WORKSHOP_ACCOUNT_ID`, start Docker, then:

```bash
bash scripts/deploy.sh v1
```

Then follow [Model Registry and CI/CD](docs/model-registry-ci-cd.md) to approve the package and run the
deployment workflow.

## Run the triage application

```bash
uv pip install -r app/requirements.txt
aws cloudformation deploy --template-file app/guardrail.yaml --stack-name complaint-triage-guardrail
aws cloudformation describe-stacks --stack-name complaint-triage-guardrail --query "Stacks[0].Outputs"
export BEDROCK_GUARDRAIL_ID=<GuardrailId> BEDROCK_GUARDRAIL_VERSION=<GuardrailVersion>
export FM_PROVIDER=groq
read -rs -p "Groq API key: " GROQ_API_KEY && export GROQ_API_KEY
python app/triage.py events/subscriber-complaint.json
python app/triage.py events/prompt-attack.json
GROQ_MODEL=does-not-exist python app/triage.py events/subscriber-complaint.json   # failure demo
```

## Cleanup

Follow [cost and cleanup](docs/costing.md), then
`aws cloudformation delete-stack --stack-name complaint-triage-guardrail`.

## Reused code and own contributions

Base: [sagemaker-ai-signal-to-action-workshop](https://github.com/rav94/sagemaker-ai-signal-to-action-workshop)
(MIT, Ravindu Fernando). The validation pattern was informed by
[ai-signal-insight-action-workshop](https://github.com/rav94/ai-signal-insight-action-workshop) (MIT, Emojot Inc.).

| Reused | Changed or new for this assessment (with AI assistance) |
|---|---|
| Pipeline, registry, serving container, deployment workflow, CloudFormation, workshop docs | Magazine data rows, two-metric gate (`gate.json`), model features, `app/`, `tests/`, CI test step, this README, decision note |

## Evidence

_Add links or screenshots: pipeline run, registry approval, deployment run, inference, triage runs, video._
